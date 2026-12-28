import SurpyvalProofs.CountTactics

/-!
# The strips of the 200 units, part D

Strips of shapes for `CountOf200.lean`. A program chose the numbers. Nothing of it is believed: `dyadic_interval` and `norm_num` check each number, and Lean's kernel their work. It takes some minutes.
-/

open Real Set

namespace Surpyval

lemma z3_1 : ∀ b ∈ Icc ((43 / 10) : ℝ) (23 / 5), (0 < rateSlopeOn ((-281 / 125) : ℝ) ((-78341 / 100000) - (1 / 50)) b ∧ rateSlopeOn ((-281 / 125) : ℝ) ((-78341 / 100000) + (1 / 50)) b < 0) ∧
    ∀ u ∈ Icc (-(1 / 50) : ℝ) (1 / 50), lineBend ((-281 / 125) : ℝ) ((-78341 / 100000) + u) b < 0 ∧
      rateSlopeMoves ((-281 / 125) : ℝ) ((-78341 / 100000) + u) b ^ 2 < lineBend ((-281 / 125) : ℝ) ((-78341 / 100000) + u) b * rateBends ((-281 / 125) : ℝ) ((-78341 / 100000) + u) b := by
  intro b hb
  refine ⟨edges (p := (-281 / 125)) (c := (-78341 / 100000)) (m := (89 / 20)) (h := (3 / 20)) (t := (1 / 50)) (s₁ := (247 / 500)) (s₂ := (259 / 500))
    (k₁ := (29 / 25)) (k₂ := (117 / 100))
    (by norm_num) (use_rate_ge (by steep_mid) (by near_num)) (use_rate_le (by steep_mid) (by near_num)) (fun b hb => use_moves (by steep_all) (by near_all)) (fun b hb => use_moves (by steep_all) (by near_all))
    (by norm_num) (by norm_num) (by norm_num at hb ⊢; exact hb), fun u hu => ?_⟩
  exact dips (A := (111 / 500)) (E := (98 / 5)) (C := (31 / 20)) (by norm_num) (by norm_num) (use_bend_le (by steep_all) (by near_all)) (use_bends_le (by steep_all) (by near_all)) (use_moves (by steep_all) (by near_all)) (by norm_num)

lemma z3_2 : ∀ b ∈ Icc ((23 / 5) : ℝ) (49 / 10), (0 < rateSlopeOn ((-281 / 125) : ℝ) ((-78341 / 100000) - (1 / 50)) b ∧ rateSlopeOn ((-281 / 125) : ℝ) ((-78341 / 100000) + (1 / 50)) b < 0) ∧
    ∀ u ∈ Icc (-(1 / 50) : ℝ) (1 / 50), lineBend ((-281 / 125) : ℝ) ((-78341 / 100000) + u) b < 0 ∧
      rateSlopeMoves ((-281 / 125) : ℝ) ((-78341 / 100000) + u) b ^ 2 < lineBend ((-281 / 125) : ℝ) ((-78341 / 100000) + u) b * rateBends ((-281 / 125) : ℝ) ((-78341 / 100000) + u) b := by
  intro b hb
  refine ⟨edges (p := (-281 / 125)) (c := (-78341 / 100000)) (m := (19 / 4)) (h := (3 / 20)) (t := (1 / 50)) (s₁ := (49 / 100)) (s₂ := (521 / 1000))
    (k₁ := (497 / 500)) (k₂ := (101 / 100))
    (by norm_num) (use_rate_ge (by steep_mid) (by near_num)) (use_rate_le (by steep_mid) (by near_num)) (fun b hb => use_moves (by steep_all) (by near_all)) (fun b hb => use_moves (by steep_all) (by near_all))
    (by norm_num) (by norm_num) (by norm_num at hb ⊢; exact hb), fun u hu => ?_⟩
  exact dips (A := (133 / 1000)) (E := (98 / 5)) (C := (133 / 100)) (by norm_num) (by norm_num) (use_bend_le (by steep_all) (by near_all)) (use_bends_le (by steep_all) (by near_all)) (use_moves (by steep_all) (by near_all)) (by norm_num)

/-- One peak at most on these. -/
lemma single3 {b b' T T' : ℝ} (hb : b ∈ Icc ((43 / 10) : ℝ) (49 / 10)) (hb' : b' ∈ Icc ((43 / 10) : ℝ) (49 / 10)) (h : Flat b T) (h' : Flat b' T') : b = b' ∧ T = T' := by
  have all : ∀ b ∈ Icc ((43 / 10) : ℝ) (49 / 10), (0 < rateSlopeOn ((-281 / 125) : ℝ) ((-78341 / 100000) - (1 / 50)) b ∧ rateSlopeOn ((-281 / 125) : ℝ) ((-78341 / 100000) + (1 / 50)) b < 0) ∧
      ∀ u ∈ Icc (-(1 / 50) : ℝ) (1 / 50), lineBend ((-281 / 125) : ℝ) ((-78341 / 100000) + u) b < 0 ∧
        rateSlopeMoves ((-281 / 125) : ℝ) ((-78341 / 100000) + u) b ^ 2 < lineBend ((-281 / 125) : ℝ) ((-78341 / 100000) + u) b * rateBends ((-281 / 125) : ℝ) ((-78341 / 100000) + u) b := by
    intro b hb
    rcases le_or_gt b (23 / 5) with h0 | h0
    · exact z3_1 b ⟨hb.1, h0⟩
    exact z3_2 b ⟨h0.le, hb.2⟩
  exact one_flat (convex_Icc _ _) (fun b hb => lt_of_lt_of_le (by norm_num) hb.1) (fun b hb => (all b hb).1) (fun b hb => (all b hb).2) hb hb' h h'

lemma q4_01 : ∀ b ∈ Icc ((49 / 10) : ℝ) (26 / 5), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-1131 / 500)) (c := (-179 / 250)) (m := (101 / 20)) (h := (3 / 20)) (t := (7 / 1000)) (s₁ := (22 / 125)) (s₂ := (177 / 1000))
    (k₁ := (51 / 50)) (k₂ := (51 / 50)) (K := (161 / 125)) (C := (227 / 200)) (d := (34853 / 100000)) (by norm_num) (use_rate_ge (by steep_mid) (by near_num)) (use_rate_le (by steep_mid) (by near_num)) (fun b hb => use_moves (by steep_all) (by near_all)) (fun b hb => use_moves (by steep_all) (by near_all))
    (by norm_num) (by norm_num) (Or.inr (use_slope_le (by steep_mid) (by near_num))) (fun b hb => use_bend (by steep_all) (by near_all)) (fun b hb u hu => use_moves (by steep_all) (by near_all)) (by norm_num)
  norm_num at h ⊢
  exact h

lemma q4_02 : ∀ b ∈ Icc ((26 / 5) : ℝ) (11 / 2), ∀ T, ¬Flat b T := by
  have h := no_flat (p := (-2269 / 1000)) (c := (-67951 / 100000)) (m := (107 / 20)) (h := (3 / 20)) (t := (69 / 10000)) (s₁ := (173 / 1000)) (s₂ := (87 / 500))
    (k₁ := (101 / 100)) (k₂ := (101 / 100)) (K := (149 / 125)) (C := (1113 / 1000)) (d := (52809 / 100000)) (by norm_num) (use_rate_ge (by steep_mid) (by near_num)) (use_rate_le (by steep_mid) (by near_num)) (fun b hb => use_moves (by steep_all) (by near_all)) (fun b hb => use_moves (by steep_all) (by near_all))
    (by norm_num) (by norm_num) (Or.inr (use_slope_le (by steep_mid) (by near_num))) (fun b hb => use_bend (by steep_all) (by near_all)) (fun b hb u hu => use_moves (by steep_all) (by near_all)) (by norm_num)
  norm_num at h ⊢
  exact h

/-- No peak on these. -/
lemma quiet4 : ∀ b ∈ Icc ((49 / 10) : ℝ) (11 / 2), ∀ T, Flat b T → NoTop b T := by
  intro b hb T hF
  rcases le_or_gt b (26 / 5) with h0 | h0
  · exact absurd hF (q4_01 b ⟨hb.1, h0⟩ T)
  exact absurd hF (q4_02 b ⟨h0.le, hb.2⟩ T)

end Surpyval
