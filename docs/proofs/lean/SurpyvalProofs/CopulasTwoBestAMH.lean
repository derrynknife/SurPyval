import SurpyvalProofs.CopulasTwoBest
import SurpyvalProofs.CopulasJointAMH

/-!
# Data with two best answers: the AMH

`docs/proofs/copulas.rst`, Theorem 4 (c): one row with `v = 0.65` and `u` between 0.40 and 0.45.
-/

open Real Set Filter Topology

namespace Surpyval.CopulasTwoBest

open CopulasAMH

/-- A parabola that opens upwards does not come back. -/
lemma no_return {A B C x y : ℝ} (C0 : 0 ≤ C) (hx : -1 < x) (hxy : x < y) (neg : A + B * -1 + C * (-1) ^ 2 < 0)
    (qx : 0 ≤ A + B * x + C * x ^ 2) (qy : A + B * y + C * y ^ 2 ≤ 0) : False := by
  have d1 : 0 < x + 1 := by linarith
  have d2 : 0 < y - x := by linarith
  have e1 : 0 < (x + 1) * (B + C * (x - 1)) := by
    have : (x + 1) * (B + C * (x - 1)) = (A + B * x + C * x ^ 2) - (A + B * -1 + C * (-1) ^ 2) := by ring
    rw [this]; linarith
  have e2 : 0 < B + C * (x - 1) := (mul_pos_iff_of_pos_left d1).mp e1
  have e3 : (y - x) * (B + C * (x + y)) ≤ 0 := by
    have : (y - x) * (B + C * (x + y)) = (A + B * y + C * y ^ 2) - (A + B * x + C * x ^ 2) := by ring
    rw [this]; linarith
  have e4 : B + C * (x + y) ≤ 0 := by
    by_contra k; push Not at k; exact absurd (mul_pos d2 k) (not_lt.mpr e3)
  have e5 : 0 ≤ C * (y + 1) := mul_nonneg C0 (by linarith)
  linarith

/-- A point as high as the two ends: the slope is not below 0 before it and not above 0 after it. -/
lemma between_ends {f q w : ℝ → ℝ} (hf : ∀ x ∈ Icc (-1 : ℝ) 1, HasDerivAt f (q x / w x) x)
    (hw : ∀ x ∈ Icc (-1 : ℝ) 1, 0 < w x) {t : ℝ} (ht : t ∈ Ioo (-1 : ℝ) 1) (h1 : f (-1) ≤ f t) (h2 : f 1 ≤ f t) :
    ∃ x y, -1 < x ∧ x < y ∧ 0 ≤ q x ∧ q y ≤ 0 := by
  obtain ⟨x, hx, ex⟩ := exists_hasDerivAt_eq_slope f (fun x => q x / w x) ht.1
    (fun x hx => (hf x ⟨hx.1, hx.2.trans ht.2.le⟩).continuousAt.continuousWithinAt)
    fun x hx => hf x ⟨hx.1.le, hx.2.le.trans ht.2.le⟩
  obtain ⟨y, hy, ey⟩ := exists_hasDerivAt_eq_slope f (fun x => q x / w x) ht.2
    (fun x hx => (hf x ⟨ht.1.le.trans hx.1, hx.2⟩).continuousAt.continuousWithinAt)
    fun x hx => hf x ⟨ht.1.le.trans hx.1.le, hx.2.le⟩
  refine ⟨x, y, hx.1, hx.2.trans hy.1, ?_, ?_⟩
  · have := div_nonneg (sub_nonneg.mpr h1) (show 0 ≤ t - -1 by linarith [ht.1])
    rw [← ex] at this
    by_contra k; push Not at k
    exact absurd (div_neg_of_neg_of_pos k (hw x ⟨hx.1.le, hx.2.le.trans ht.2.le⟩)) (not_lt.mpr this)
  · have := div_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr h2) (show 0 ≤ 1 - t by linarith [ht.2])
    rw [← ey] at this
    by_contra k; push Not at k
    exact absurd (div_pos k (hw y ⟨ht.1.le.trans hy.1.le, hy.2.le⟩)) (not_lt.mpr this)

lemma quad_eval (u v x : ℝ) : (quad (u, v)).eval x = (2 * ((1 - u) * (1 - v)) + 2 * (u * v) - 1)
    + 2 * ((1 - u) * (1 - v)) * (2 * (u * v) - (1 - u) * (1 - v)) * x + ((1 - u) * (1 - v)) ^ 2 * x ^ 2 := by
  simp only [quad, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_X,
    Polynomial.eval_pow]

lemma amh_between {u v t : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1) (ht : t ∈ Ioo (-1 : ℝ) 1)
    (h1 : log (den (-1) u v) ≤ log (den t u v)) (h2 : log (den 1 u v) ≤ log (den t u v)) :
    ∃ x y, -1 < x ∧ x < y ∧ 0 ≤ (quad (u, v)).eval x ∧ (quad (u, v)).eval y ≤ 0 := by
  have a : ∀ x ∈ Icc (-1 : ℝ) 1, HasDerivAt (fun t => log (den t u v))
      ((fun x => (quad (u, v)).eval x) x / (fun x => (under (u, v)).eval x) x) x := fun x hx =>
    log_den_slope (k := (u, v)) hx hu hv
  have b : ∀ x ∈ Icc (-1 : ℝ) 1, 0 < (fun x => (under (u, v)).eval x) x := fun x hx =>
    under_pos (k := (u, v)) hx hu hv
  exact between_ends a b ht h1 h2

/-- With `Q (-1) < 0` the density falls and then rises, or not: it is highest at an end of the range. -/
lemma amh_ends {u v : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1)
    (neg : (quad (u, v)).eval (-1) < 0) (same : den (-1) u v = den 1 u v) :
    ∀ t ∈ Ioo (-1 : ℝ) 1, den t u v < den (-1) u v := by
  intro t ht
  by_contra c
  push Not at c
  have pos := den_pos (t := -1) (by norm_num) hu hv
  have c1 := log_le_log pos c
  obtain ⟨x, y, h1, h2, qx, qy⟩ := amh_between hu hv ht c1 (by rw [← same]; exact c1)
  rw [quad_eval] at neg qx qy
  exact no_return (sq_nonneg _) h1 h2 neg qx qy

/-- **Theorem 4 (c)** of copulas.rst, the AMH. -/
theorem four_c_amh : ∃ u ∈ Icc (0.40 : ℝ) 0.45, TwoBest (Icc (-1) 1) fun t => log (den t u 0.65) := by
  have cont : ContinuousOn (fun u : ℝ => den 1 u 0.65 - den (-1) u 0.65) (Icc 0.40 0.45) := by
    have one : ∀ t ∈ Icc (-1 : ℝ) 1, ContinuousOn (fun u : ℝ => den t u 0.65) (Icc 0.40 0.45) := by
      intro t ht u hu
      have u0 : u ∈ Ioo (0 : ℝ) 1 := by
        have a := hu.1; have b := hu.2; norm_num at a b
        exact ⟨by linarith, by linarith⟩
      exact CopulasJoint.den_move (T := fun _ => t) (y := fun _ => 0.65) ht tendsto_const_nhds u0
        (tendsto_id.mono_left nhdsWithin_le_nhds) (by norm_num) tendsto_const_nhds
    exact (one 1 (by norm_num)).sub (one (-1) (by norm_num))
  have h := intermediate_value_Icc (show (0.40 : ℝ) ≤ 0.45 by norm_num) cont
  obtain ⟨u, hu, e⟩ := h (show (0 : ℝ) ∈ _ by constructor <;> (unfold den; norm_num))
  have e : den (-1) u 0.65 = den 1 u 0.65 := by
    simp only at e; linarith
  have u0 : u ∈ Ioo (0 : ℝ) 1 := ⟨by have := hu.1; norm_num at this ⊢; linarith, by have := hu.2; norm_num at this ⊢; linarith⟩
  have v0 : (0.65 : ℝ) ∈ Ioo (0 : ℝ) 1 := by norm_num
  have inner := amh_ends u0 v0 (by
    rw [quad_eval]
    have a := hu.1; have b := hu.2
    norm_num at a b ⊢; nlinarith) e
  have pos : ∀ t ∈ Icc (-1 : ℝ) 1, 0 < den t u 0.65 := fun t ht => den_pos ht u0 v0
  refine ⟨u, hu, -1, by norm_num, 1, by norm_num, fun x hx => ?_, by simp only [e], 0, by norm_num, by norm_num,
    by norm_num, log_lt_log (pos 0 (by norm_num)) (inner 0 (by norm_num))⟩
  refine log_le_log (pos x hx) ?_
  rcases hx.1.eq_or_lt with h | h
  · rw [← h]
  · rcases hx.2.eq_or_lt with k | k
    · rw [k, e]
    · exact (inner x ⟨h, k⟩).le

end Surpyval.CopulasTwoBest

#print axioms Surpyval.CopulasTwoBest.four_c_amh
