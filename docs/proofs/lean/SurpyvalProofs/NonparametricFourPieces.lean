import SurpyvalProofs.NonparametricSlopes

/-!
# Closed windows with censoring: two examples on four pieces

Theorems 13 and 16 of `docs/proofs/nonparametric.rst`. The page's pieces 1 to 4 are here 0 to 3. The first shows that the counts
can decide whether there is a best answer, the second that there can be a peak that is not the best answer.
-/

open Set Filter Topology Real

namespace Surpyval.NonparametricFourPieces

open Surpyval.NP NonparametricSlopes GeneralBest

/-! ## Theorem 13 -/

/-- The supports: 1; 2 to 3; 1; 4. -/
def countS : Fin 4 → Set (Fin 4) := ![{0}, {1, 2}, {0}, {3}]

/-- The windows: 1 to 4; 1 to 4; 1 to 2; 3 to 4. -/
def countW : Fin 4 → Set (Fin 4) := ![univ, univ, {0, 1}, {2, 3}]

/-- The counts: 1, 1, v, 4. -/
def countN (v : ℕ) : Fin 4 → ℝ := ![1, 1, v, 4]

lemma count_masses (p : Fin 4 → ℝ) : (massOf p (countS 0) = p 0 ∧ massOf p (countS 1) = p 1 + p 2 ∧ massOf p (countS 2) = p 0 ∧ massOf p (countS 3) = p 3) ∧
    massOf p (countW 0) = p 0 + p 1 + p 2 + p 3 ∧ massOf p (countW 1) = p 0 + p 1 + p 2 + p 3 ∧ massOf p (countW 2) = p 0 + p 1 ∧
      massOf p (countW 3) = p 2 + p 3 := by
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_⟩ <;> rw [massOf, Fin.sum_univ_four] <;> simp [countS, countW]

lemma count_lik (v : ℕ) (p : Fin 4 → ℝ) : pieceLik countS countW (countN v) p =
    p 0 / (p 0 + p 1 + p 2 + p 3) * ((p 1 + p 2) / (p 0 + p 1 + p 2 + p 3)) * (p 0 / (p 0 + p 1)) ^ v * (p 3 / (p 2 + p 3)) ^ 4 := by
  obtain ⟨⟨s0, s1, s2, s3⟩, w0, w1, w2, w3⟩ := count_masses p
  have n4 : countN v 3 = ((4 : ℕ) : ℝ) := by simp [countN]
  rw [pieceLik, Fin.prod_univ_four, s0, s1, s2, s3, w0, w1, w2, w3, n4, rpow_natCast]
  simp [countN]

lemma count_allowed {p : Fin 4 → ℝ} (h : p ∈ Masses countW) :
    (∀ k, 0 ≤ p k) ∧ p 0 + p 1 + p 2 + p 3 = 1 ∧ 0 < p 0 + p 1 ∧ 0 < p 2 + p 3 := by
  obtain ⟨⟨h0, h1⟩, h2⟩ := h
  obtain ⟨-, w0, w1, w2, w3⟩ := count_masses p
  exact ⟨h0, by rwa [Fin.sum_univ_four] at h1, by rw [← w2]; exact h2 2, by rw [← w3]; exact h2 3⟩

/-- `z^4 (1 - z w)^3 < 1 - w` for `0 ≤ z ≤ 1` and `0 < w ≤ 0.66`. -/
lemma count_ineq {z w : ℝ} (hz : 0 ≤ z) (hz1 : z ≤ 1) (hw : 0 < w) (hw1 : w ≤ 0.66) : z ^ 4 * (1 - z * w) ^ 3 < 1 - w := by
  have h0 : 0 ≤ 1 - z * w := by nlinarith
  have hm : 0 ≤ z * (1 - z * w) := mul_nonneg hz h0
  have h1 : z ^ 4 * (1 - z * w) ^ 3 ≤ (z * (1 - z * w)) ^ 3 := by
    have : z ^ 4 * (1 - z * w) ^ 3 = z * (z * (1 - z * w)) ^ 3 := by ring
    rw [this]; exact mul_le_of_le_one_left (pow_nonneg hm 3) hz1
  refine h1.trans_lt ?_
  rcases le_total w (1 / 2) with h | h
  · have h2 : z * (1 - z * w) ≤ 1 - w := by nlinarith [mul_nonneg (sub_nonneg.2 hz1) (show 0 ≤ 1 - w * (1 + z) by nlinarith)]
    have h3 := pow_le_pow_left₀ hm h2 3
    have h4 : (1 - w) ^ 3 < 1 - w := by
      have : 0 < 1 - w := by linarith
      have h5 : (1 - w) ^ 2 < 1 := by nlinarith
      have h6 := mul_lt_mul_of_pos_left h5 this
      linarith [show (1 - w) ^ 3 = (1 - w) * (1 - w) ^ 2 by ring]
    linarith
  · have h2 : z * (1 - z * w) ≤ 1 / 2 := by nlinarith [sq_nonneg (z * w - 1 / 2), sq_nonneg (z - 1)]
    have h3 := pow_le_pow_left₀ hm h2 3
    norm_num at h3 hw1 ⊢; linarith

/-- With `v = 1` every allowed masses stay below `4 / 27`. -/
lemma count_one_lt {a c b d : ℝ} (ha : 0 ≤ a) (hc : 0 ≤ c) (hb : 0 ≤ b) (hd : 0 ≤ d) (h1 : a + c + b + d = 1) (hs : 0 < a + c) (hu : 0 < b + d) :
    a * (c + b) * (a / (a + c)) * (d / (b + d)) ^ 4 < 4 / 27 := by
  -- `s` is the mass of the first window, `z` the share of the last piece in the last one
  obtain ⟨z, hz⟩ : ∃ z, z = d / (b + d) := ⟨_, rfl⟩
  have hz0 : 0 ≤ z := by rw [hz]; positivity
  have hz1 : z ≤ 1 := by rw [hz, div_le_one hu]; linarith
  have hd' : d = z * (b + d) := by rw [hz]; field_simp
  rw [← hz]
  set s := a + c with hs'
  have hu' : b + d = 1 - s := by linarith
  have ht : c + b = 1 - z * (1 - s) - a := by rw [← hu']; linarith
  set t := 1 - z * (1 - s)
  have ht0 : 0 ≤ t := by nlinarith
  have has : a ≤ s := by linarith
  have hta : 0 ≤ t - a := by rw [← ht]; linarith
  have hz4 : 0 ≤ z ^ 4 := by positivity
  rw [ht]
  have e : a * (t - a) * (a / s) * z ^ 4 = a ^ 2 * (t - a) * z ^ 4 / s := by ring
  rw [e, div_lt_iff₀ hs]
  rcases le_total s 0.34 with h | h
  · -- `r (1 - r)^4` is at most 0.082
    have h2 : (1 - z) * z ^ 4 ≤ 0.082 := by nlinarith [sq_nonneg (z ^ 2 - 16 / 25), sq_nonneg (z - 4 / 5), sq_nonneg (z ^ 2 - 4 / 5 * z), mul_nonneg hz0 (sq_nonneg (z - 4 / 5)), mul_nonneg hz0 (sq_nonneg (z ^ 2 - 16 / 25)), mul_nonneg (mul_nonneg hz0 hz0) (mul_nonneg hz0 (sq_nonneg (z - 4 / 5)))]
    have h3 : t - a ≤ s + (1 - z) := by nlinarith
    have h4 : a ^ 2 * (t - a) * z ^ 4 ≤ s ^ 2 * (s + (1 - z)) * z ^ 4 := by
      gcongr
    have h5 : z ^ 4 ≤ 1 := pow_le_one₀ hz0 hz1
    have h6 : s ^ 2 * (s + (1 - z)) * z ^ 4 = s * (s ^ 2 * z ^ 4 + s * ((1 - z) * z ^ 4)) := by ring
    have h7 : s ^ 2 * z ^ 4 + s * ((1 - z) * z ^ 4) ≤ 0.34 ^ 2 * 1 + 0.34 * 0.082 := by
      have : 0 ≤ (1 - z) * z ^ 4 := mul_nonneg (by linarith) hz4
      gcongr
    have h8 : (0.34 : ℝ) ^ 2 * 1 + 0.34 * 0.082 < 4 / 27 := by norm_num
    nlinarith
  · have h2 : a ^ 2 * (t - a) ≤ 4 / 27 * t ^ 3 := by nlinarith [mul_nonneg (show 0 ≤ t / 3 + a by positivity) (sq_nonneg (a - 2 / 3 * t))]
    have h3 := count_ineq (w := 1 - s) hz0 hz1 (by linarith) (by norm_num at h ⊢; linarith)
    have h4 := mul_le_mul_of_nonneg_right h2 hz4
    nlinarith

/-- **Theorem 13** of nonparametric.rst, `v = 1`: there is no best answer. -/
theorem counts_decide_none : ¬ ∃ p, PieceBest countS countW (countN 1) p := by
  rintro ⟨p, hp, hW, hbest⟩
  obtain ⟨hm, he⟩ := mem_masses_scale (S := countS) (n := countN 1) hp hW
  set q := (∑ y, p y)⁻¹ • p
  obtain ⟨q0, q1, q2, q3⟩ := count_allowed hm
  have lt : pieceLik countS countW (countN 1) q < 4 / 27 := by
    rw [count_lik, q1, div_one, div_one, pow_one]
    exact count_one_lt (q0 0) (q0 1) (q0 2) (q0 3) q1 q2 q3
  -- masses `2, 1, 0, t` with a small `t`
  have near : Tendsto (fun t : ℝ => pieceLik countS countW (countN 1) ![2, 1, 0, t]) (𝓝[>] 0) (𝓝 (4 / 27)) := by
    have : Tendsto (fun t : ℝ => 2 / (3 + t) * (1 / (3 + t)) * (2 / 3)) (𝓝[>] 0) (𝓝 (2 / (3 + 0) * (1 / (3 + 0)) * (2 / 3))) := by
      have h : ContinuousAt (fun t : ℝ => 2 / (3 + t) * (1 / (3 + t)) * (2 / 3)) 0 := by
        have : (3 : ℝ) + 0 ≠ 0 := by norm_num
        fun_prop (disch := assumption)
      exact h.tendsto.mono_left nhdsWithin_le_nhds
    rw [show (4 : ℝ) / 27 = 2 / (3 + 0) * (1 / (3 + 0)) * (2 / 3) by norm_num]
    refine this.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with t ht
    have ht : t ≠ 0 := (ne_of_gt ht)
    rw [count_lik]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    rw [zero_add, div_self ht]; norm_num
  obtain ⟨t, ht, ht0⟩ := ((near.eventually (lt_mem_nhds lt)).and self_mem_nhdsWithin).exists
  have ht0 : 0 < t := ht0
  refine absurd (hbest ![2, 1, 0, t] (fun k => by fin_cases k <;> simp [ht0.le]) fun i => ?_) (not_le.2 (he ▸ ht))
  obtain ⟨-, w0, w1, w2, w3⟩ := count_masses ![2, 1, 0, t]
  fin_cases i
  · show 0 < massOf _ (countW 0); rw [w0]; simp; linarith
  · show 0 < massOf _ (countW 1); rw [w1]; simp; linarith
  · show 0 < massOf _ (countW 2); rw [w2]; simp; norm_num
  · show 0 < massOf _ (countW 3); rw [w3]; simpa using ht0

/-- `x^31 (1 - x)` is below 0.012. -/
lemma count_thirty {x : ℝ} (hx : 0 ≤ x) (hx1 : x ≤ 1) : x ^ 31 * (1 - x) ≤ 0.012 := by
  have h1 : x ≤ exp (x - 1) := by linarith [add_one_le_exp (x - 1)]
  have h2 : x ^ 31 ≤ exp (31 * (x - 1)) := by
    have := pow_le_pow_left₀ hx h1 31
    rwa [← exp_natCast_mul] at this
  have h3 : 31 * (1 - x) ≤ exp (31 * (1 - x) - 1) := by linarith [add_one_le_exp (31 * (1 - x) - 1)]
  have h4 : x ^ 31 * (31 * (1 - x)) ≤ exp (31 * (x - 1)) * exp (31 * (1 - x) - 1) := by
    apply mul_le_mul h2 h3 (by linarith) (exp_pos _).le
  rw [← exp_add, show 31 * (x - 1) + (31 * (1 - x) - 1) = -1 by ring] at h4
  have := exp_neg_one_lt_d9
  norm_num at this ⊢; linarith

/-- Where the value is above 0.016 both windows have a mass above some number. -/
lemma count_far {p : Fin 4 → ℝ} (hp : p ∈ Masses countW) (h : 0.016 ≤ pieceLik countS countW (countN 30) p) : 0.016 ≤ p 0 + p 1 ∧ 0.004 ≤ p 2 + p 3 := by
    obtain ⟨p0, p1, p2, p3⟩ := count_allowed hp
    rw [count_lik, p1, div_one, div_one] at h
    have a0 := p0 0; have c0 := p0 1; have b0 := p0 2; have d0 := p0 3
    have z0 : 0 ≤ p 3 / (p 2 + p 3) := by positivity
    have z1 : (p 3 / (p 2 + p 3)) ^ 4 ≤ 1 := pow_le_one₀ z0 (by rw [div_le_one p3]; linarith)
    have x0 : 0 ≤ p 0 / (p 0 + p 1) := by positivity
    have x1 : p 0 / (p 0 + p 1) ≤ 1 := by rw [div_le_one p2]; linarith
    have y1 : (p 0 / (p 0 + p 1)) ^ 30 ≤ 1 := pow_le_one₀ x0 x1
    have h1 : 0.016 ≤ p 0 * (p 1 + p 2) * (p 0 / (p 0 + p 1)) ^ 30 := h.trans (mul_le_of_le_one_right (by positivity) z1)
    have h2 : p 0 * (p 1 + p 2) * (p 0 / (p 0 + p 1)) ^ 30 ≤ p 0 * (p 1 + p 2) := mul_le_of_le_one_right (by positivity) y1
    refine ⟨by nlinarith, ?_⟩
    -- `p 0 p 1 x^30 = s^2 x^31 (1 - x)`
    have h3 : p 0 * p 1 * (p 0 / (p 0 + p 1)) ^ 30 ≤ 0.012 := by
      set x := p 0 / (p 0 + p 1) with hx
      have e0 : p 0 = x * (p 0 + p 1) := by rw [hx]; field_simp
      have e1 : p 1 = (1 - x) * (p 0 + p 1) := by linarith
      have h4 : p 0 * p 1 * x ^ 30 = (p 0 + p 1) ^ 2 * (x ^ 31 * (1 - x)) := by
        calc p 0 * p 1 * x ^ 30 = (x * (p 0 + p 1)) * ((1 - x) * (p 0 + p 1)) * x ^ 30 := by rw [← e0, ← e1]
          _ = _ := by ring
      rw [h4]
      have h5 := count_thirty x0 x1
      have h6 : 0 ≤ x ^ 31 * (1 - x) := mul_nonneg (pow_nonneg x0 _) (by linarith)
      exact (mul_le_of_le_one_left h6 (pow_le_one₀ p2.le (by linarith))).trans h5
    have h7 : p 0 * p 2 * (p 0 / (p 0 + p 1)) ^ 30 ≤ p 2 := by
      have : p 0 * p 2 ≤ p 2 := mul_le_of_le_one_left b0 (by linarith)
      exact (mul_le_of_le_one_right (by positivity) y1).trans this
    have h8 : p 0 * (p 1 + p 2) * (p 0 / (p 0 + p 1)) ^ 30 = p 0 * p 1 * (p 0 / (p 0 + p 1)) ^ 30 + p 0 * p 2 * (p 0 / (p 0 + p 1)) ^ 30 := by ring
    norm_num at h1 h3 ⊢; linarith

/-- Masses with some in both of the small windows. -/
def countK : Set (Fin 4 → ℝ) := {p | IsMasses p ∧ 0.016 ≤ p 0 + p 1 ∧ 0.004 ≤ p 2 + p 3}

lemma countK_sub : countK ⊆ Masses countW := fun p ⟨h1, h2, h3⟩ => by
    refine ⟨h1, fun i => ?_⟩
    obtain ⟨-, w0, w1, w2, w3⟩ := count_masses p
    norm_num at h2 h3
    fin_cases i
    · show 0 < massOf _ (countW 0); rw [w0]; linarith
    · show 0 < massOf _ (countW 1); rw [w1]; linarith
    · show 0 < massOf _ (countW 2); rw [w2]; linarith
    · show 0 < massOf _ (countW 3); rw [w3]; linarith

lemma countK_compact : IsCompact countK := by
    refine (isCompact_univ_pi fun _ : Fin 4 => isCompact_Icc (a := (0 : ℝ)) (b := 1)).of_isClosed_subset ?_ fun p hp k _ => ⟨hp.1.1 k, ?_⟩
    · have e : countK = (⋂ k, {p | 0 ≤ p k}) ∩ {p | ∑ k, p k = 1} ∩ {p | 0.016 ≤ p 0 + p 1} ∩ {p | 0.004 ≤ p 2 + p 3} := by
        ext p; simp [countK, IsMasses, and_assoc]
      rw [e]
      exact (((isClosed_iInter fun k => isClosed_le continuous_const (continuous_apply k)).inter (isClosed_eq (by fun_prop) continuous_const)).inter
        (isClosed_le continuous_const (by fun_prop))).inter (isClosed_le continuous_const (by fun_prop))
    · rw [← hp.1.2]; exact Finset.single_le_sum (fun j _ => hp.1.1 j) (Finset.mem_univ k)

lemma countN_pos {v : ℕ} (hv : 0 < v) (i : Fin 4) : 0 < countN v i := by fin_cases i <;> simp [countN, hv]

lemma countK_cont : ContinuousOn (pieceLik countS countW (countN 30)) countK := fun _ hp =>
  (continuousAt_pieceLik (countN_pos (by norm_num)) (countK_sub hp).2).continuousWithinAt

/-- **Theorem 13**, `v = 30`: the same rows with other counts have a best answer. -/
theorem counts_decide_some : ∃ p, PieceBest countS countW (countN 30) p := by
  let x₀ : Fin 4 → ℝ := ![1 / 3, 0, 1 / 12, 7 / 12]
  have x0K : x₀ ∈ countK := ⟨⟨fun k => by fin_cases k <;> simp [x₀] <;> norm_num, by simp [x₀, Fin.sum_univ_four]; norm_num⟩, by simp [x₀]; norm_num, by simp [x₀]; norm_num⟩
  have v0 : 0.016 ≤ pieceLik countS countW (countN 30) x₀ := by rw [count_lik]; simp [x₀]; norm_num
  obtain ⟨p, hp⟩ := exists_highest_of_bounded countK_compact countK_sub countK_cont (countK_sub x0K) fun p hp h => ⟨hp.1, count_far hp (v0.trans h)⟩
  refine ⟨p, hp.1.1.1, hp.1.2, fun q hq hqW => ?_⟩
  obtain ⟨hm, he⟩ := mem_masses_scale (S := countS) (n := countN 30) hq hqW
  rw [← he]; exact hp.2 _ hm

/-! ## Theorem 16 -/

/-- The supports: 4; 3 to 4; 2 to 3; 1 to 2. -/
def twoS : Fin 4 → Set (Fin 4) := ![{3}, {2, 3}, {1, 2}, {0, 1}]

/-- The windows: 2 to 4; 2 to 4; 1 to 4; 1 to 3. -/
def twoW : Fin 4 → Set (Fin 4) := ![{1, 2, 3}, {1, 2, 3}, univ, {0, 1, 2}]

/-- The counts: 6, 7, 4, 2. -/
def twoN : Fin 4 → ℝ := ![6, 7, 4, 2]

/-- The page's peak. -/
noncomputable def twoP : Fin 4 → ℝ := ![1 / 4, 0, 1 / 4, 1 / 2]

/-- The better masses. -/
noncomputable def twoQ : Fin 4 → ℝ := ![0, 8 / 36, 1 / 36, 27 / 36]

lemma two_masses (p : Fin 4 → ℝ) : (massOf p (twoS 0) = p 3 ∧ massOf p (twoS 1) = p 2 + p 3 ∧ massOf p (twoS 2) = p 1 + p 2 ∧ massOf p (twoS 3) = p 0 + p 1) ∧
    massOf p (twoW 0) = p 1 + p 2 + p 3 ∧ massOf p (twoW 1) = p 1 + p 2 + p 3 ∧ massOf p (twoW 2) = p 0 + p 1 + p 2 + p 3 ∧
      massOf p (twoW 3) = p 0 + p 1 + p 2 := by
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_⟩ <;> (rw [massOf, Fin.sum_univ_four]; simp [twoS, twoW])

lemma two_lik (p : Fin 4 → ℝ) : pieceLik twoS twoW twoN p = (p 3 / (p 1 + p 2 + p 3)) ^ 6 * ((p 2 + p 3) / (p 1 + p 2 + p 3)) ^ 7 *
    ((p 1 + p 2) / (p 0 + p 1 + p 2 + p 3)) ^ 4 * ((p 0 + p 1) / (p 0 + p 1 + p 2)) ^ 2 := by
  obtain ⟨⟨s0, s1, s2, s3⟩, w0, w1, w2, w3⟩ := two_masses p
  have n0 : twoN 0 = ((6 : ℕ) : ℝ) := by simp [twoN]
  have n1 : twoN 1 = ((7 : ℕ) : ℝ) := by simp [twoN]
  have n2 : twoN 2 = ((4 : ℕ) : ℝ) := by simp [twoN]
  have n3 : twoN 3 = ((2 : ℕ) : ℝ) := by simp [twoN]
  rw [pieceLik, Fin.prod_univ_four, s0, s1, s2, s3, w0, w1, w2, w3, n0, n1, n2, n3, rpow_natCast, rpow_natCast, rpow_natCast, rpow_natCast]

lemma two_allowed {p : Fin 4 → ℝ} (hp : IsMasses p) (h1 : 0 < p 1 + p 2 + p 3) (h2 : 0 < p 0 + p 1 + p 2) : p ∈ Masses twoW := by
  refine ⟨hp, fun i => ?_⟩
  obtain ⟨-, w0, w1, w2, w3⟩ := two_masses p
  have h0 := hp.1 0
  fin_cases i
  · show 0 < massOf _ (twoW 0); rw [w0]; exact h1
  · show 0 < massOf _ (twoW 1); rw [w1]; exact h1
  · show 0 < massOf _ (twoW 2); rw [w2]; linarith
  · show 0 < massOf _ (twoW 3); rw [w3]; exact h2

/-- `log x ≤ x - 1`, for `x` over its value at the peak. -/
lemma two_log {x : ℝ} (c : ℝ) (hc : 0 < c) (hx : 0 < x) : log x ≤ log c + (x / c - 1) ∧ (x ≠ c → log x < log c + (x / c - 1)) := by
  have e : log x = log c + log (x / c) := by rw [log_div hx.ne' hc.ne']; ring
  rw [e]
  refine ⟨by linarith [log_le_sub_one_of_pos (div_pos hx hc)], fun h => ?_⟩
  have := log_lt_sub_one_of_pos (div_pos hx hc) (by rwa [Ne, div_eq_one_iff_eq hc.ne'])
  linarith

/-- With no mass in the second piece: the likelihood is highest at the peak, and only there. -/
lemma two_without {a c d : ℝ} (ha : 0 < a) (hc : 0 < c) (hd : 0 < d) (h1 : a + c + d = 1) :
    (d / (c + d)) ^ 6 * c ^ 4 * (a / (a + c)) ^ 2 ≤ (2 / 3) ^ 6 * (1 / 4) ^ 4 * (1 / 2) ^ 2 ∧
      (¬ (a = 1 / 4 ∧ d = 1 / 2) → (d / (c + d)) ^ 6 * c ^ 4 * (a / (a + c)) ^ 2 < (2 / 3) ^ 6 * (1 / 4) ^ 4 * (1 / 2) ^ 2) := by
  have u : 0 < c + d := by positivity
  have w : 0 < a + c := by positivity
  -- the six shares, each against its value at the peak
  have l1 := two_log (2 / 3) (by norm_num) (div_pos hd u)
  have l2 := two_log (1 / 3) (by norm_num) (div_pos hc u)
  have l3 := two_log (1 / 2) (by norm_num) (div_pos ha w)
  have l4 := two_log (1 / 2) (by norm_num) (div_pos hc w)
  have l5 := two_log (1 / 4) (by norm_num) ha
  have l6 := two_log (1 / 4) (by norm_num) hc
  have l7 := two_log (1 / 2) (by norm_num) hd
  have s1 : d / (c + d) + c / (c + d) = 1 := by rw [← add_div, add_comm d c, div_self u.ne']
  have s2 : a / (a + c) + c / (a + c) = 1 := by rw [← add_div, div_self w.ne']
  -- the log of the likelihood in terms of the shares
  have e1 : log ((d / (c + d)) ^ 6 * c ^ 4 * (a / (a + c)) ^ 2) = 4 * log (d / (c + d)) + 2 * log (c / (c + d)) + log (a / (a + c)) + log (c / (a + c)) +
      log a + log c + 2 * log d := by
    rw [log_mul (by positivity) (by positivity), log_mul (by positivity) (by positivity), log_pow, log_pow, log_pow, log_div hd.ne' u.ne', log_div hc.ne' u.ne',
      log_div ha.ne' w.ne', log_div hc.ne' w.ne']
    push_cast; ring
  have e2 : log (((2 : ℝ) / 3) ^ 6 * (1 / 4) ^ 4 * (1 / 2) ^ 2) = 4 * log (2 / 3) + 2 * log (1 / 3) + log (1 / 2) + log (1 / 2) + log (1 / 4) + log (1 / 4) + 2 * log (1 / 2) := by
    have h3 : log ((2 : ℝ) / 3) = log 2 - log 3 := log_div (by norm_num) (by norm_num)
    have h4 : log ((1 : ℝ) / 3) = -log 3 := by rw [one_div, log_inv]
    have h5 : log ((1 : ℝ) / 2) = -log 2 := by rw [one_div, log_inv]
    have h6 : log ((1 : ℝ) / 4) = -(2 * log 2) := by rw [one_div, log_inv, show (4 : ℝ) = 2 ^ 2 by norm_num, log_pow]; push_cast; ring
    rw [log_mul (by positivity) (by positivity), log_mul (by positivity) (by positivity), log_pow, log_pow, log_pow, h3, h4, h5, h6]
    push_cast; ring
  have p1 : 0 < (d / (c + d)) ^ 6 * c ^ 4 * (a / (a + c)) ^ 2 := by positivity
  constructor
  · rw [← log_le_log_iff p1 (by norm_num), e1, e2]
    linarith [l1.1, l2.1, l3.1, l4.1, l5.1, l6.1, l7.1]
  · intro hne
    rw [← log_lt_log_iff p1 (by norm_num), e1, e2]
    by_cases h : a = 1 / 4
    · linarith [l1.1, l2.1, l3.1, l4.1, l5.1, l6.1, l7.2 fun h' => hne ⟨h, h'⟩]
    · linarith [l1.1, l2.1, l3.1, l4.1, l5.2 h, l6.1, l7.1]

lemma two_powers {t : ℝ} (ht : 0 ≤ t) : (1 + 13 / 4 * t) ^ 4 ≤ (1 + t) ^ 13 := by
  rw [← sub_nonneg]; ring_nf; positivity

/-- **Theorem 16** of nonparametric.rst: with closed windows and censoring there can be a peak that is not the best answer. Four
pieces and 19 units: `twoP` is a peak, higher than all other masses near it, and `twoQ` is better. -/
theorem two_peaks : IsPeakOf (pieceLik twoS twoW twoN) (Masses twoW) twoP ∧ twoQ ∈ Masses twoW ∧
    pieceLik twoS twoW twoN twoP < pieceLik twoS twoW twoN twoQ := by
  have mP : IsMasses twoP := ⟨fun k => by fin_cases k <;> simp [twoP], by simp [twoP, Fin.sum_univ_four]; norm_num⟩
  have mQ : IsMasses twoQ := ⟨fun k => by fin_cases k <;> simp [twoQ] <;> norm_num, by simp [twoQ, Fin.sum_univ_four]; norm_num⟩
  have vP : pieceLik twoS twoW twoN twoP = (2 / 3) ^ 6 * (1 / 4) ^ 4 * (1 / 2) ^ 2 := by rw [two_lik]; simp [twoP]; norm_num
  have vQ : pieceLik twoS twoW twoN twoQ = (3 / 4) ^ 6 * (7 / 9) ^ 7 * (1 / 4) ^ 4 * (8 / 9) ^ 2 := by rw [two_lik]; simp [twoQ]; norm_num
  refine ⟨⟨two_allowed mP (by simp [twoP]; norm_num) (by simp [twoP]), ?_⟩, two_allowed mQ (by simp [twoQ]; norm_num) (by simp [twoQ]; norm_num), ?_⟩
  swap
  · rw [vP, vQ]; norm_num
  -- near the peak
  have o0 : ∀ᶠ q : Fin 4 → ℝ in 𝓝 twoP, 0 < q 0 := (continuous_apply 0).continuousAt.eventually (lt_mem_nhds (by simp [twoP]))
  have o2 : ∀ᶠ q : Fin 4 → ℝ in 𝓝 twoP, 0 < q 2 := (continuous_apply 2).continuousAt.eventually (lt_mem_nhds (by simp [twoP]))
  have o3 : ∀ᶠ q : Fin 4 → ℝ in 𝓝 twoP, 0 < q 3 := (continuous_apply 3).continuousAt.eventually (lt_mem_nhds (by simp [twoP]))
  have o4 : ∀ᶠ q : Fin 4 → ℝ in 𝓝 twoP, 0 < 9 * q 2 - 4 * q 3 := by
    have : Continuous fun q : Fin 4 → ℝ => 9 * q 2 - 4 * q 3 := by fun_prop
    exact this.continuousAt.eventually (lt_mem_nhds (by simp [twoP]; norm_num))
  filter_upwards [o0, o2, o3, o4] with q h0 h2 h3 h4 hq hne
  have sum := hq.1.2
  rw [Fin.sum_univ_four] at sum
  have h1 := hq.1.1 1
  rw [vP, two_lik, sum, div_one]
  have key := two_without (a := q 0 + q 1) (c := q 2) (d := q 3) (by linarith) h2 h3 (by linarith)
  rcases h1.eq_or_lt with hz | hz
  · -- no mass in the second piece
    rw [← hz] at key ⊢
    simp only [zero_add, add_zero] at key ⊢
    rw [div_self (by linarith : q 2 + q 3 ≠ 0), one_pow, mul_one]
    refine key.2 fun ⟨h5, h6⟩ => hne ?_
    funext k; fin_cases k
    · simpa [twoP] using h5
    · simpa [twoP] using hz.symm
    · have : q 2 = 1 / 4 := by linarith
      simpa [twoP] using this
    · simpa [twoP] using h6
  · -- some: to move it to the first piece is better
    refine lt_of_lt_of_le ?_ key.1
    have a1 : (0 : ℝ) < (q 0 + q 1) / (q 0 + q 1 + q 2) := by positivity
    refine mul_lt_mul_of_pos_right ?_ (pow_pos a1 2)
    have u : 0 < q 1 + q 2 + q 3 := by positivity
    have v : 0 < q 2 + q 3 := by positivity
    rw [div_pow, div_pow, div_pow]
    have e : q 3 ^ 6 / (q 1 + q 2 + q 3) ^ 6 * ((q 2 + q 3) ^ 7 / (q 1 + q 2 + q 3) ^ 7) * (q 1 + q 2) ^ 4 =
        q 3 ^ 6 / (q 2 + q 3) ^ 6 * (((q 2 + q 3) / (q 1 + q 2 + q 3)) ^ 13 * (q 1 + q 2) ^ 4) := by field_simp
    rw [e]
    refine mul_lt_mul_of_pos_left ?_ (by positivity)
    -- `(1 + u)^4 < (1 + r u)^13` with `13 r > 4`
    have b1 : (q 1 + q 2) / q 2 < 1 + 13 / 4 * (q 1 / (q 2 + q 3)) := by
      rw [add_div, div_self h2.ne', add_comm, add_lt_add_iff_left, div_lt_iff₀ h2]
      have : 13 / 4 * (q 1 / (q 2 + q 3)) * q 2 = q 1 * (13 / 4 * q 2 / (q 2 + q 3)) := by ring
      rw [this]
      exact lt_mul_of_one_lt_right hz (by rw [lt_div_iff₀ v]; linarith)
    have b2 : ((q 1 + q 2) / q 2) ^ 4 < ((q 1 + q 2 + q 3) / (q 2 + q 3)) ^ 13 := by
      have e2 : (q 1 + q 2 + q 3) / (q 2 + q 3) = 1 + q 1 / (q 2 + q 3) := by field_simp; ring
      rw [e2]
      exact (pow_lt_pow_left₀ b1 (by positivity) (by norm_num)).trans_le (two_powers (by positivity))
    have e3 : ((q 2 + q 3) / (q 1 + q 2 + q 3)) ^ 13 * ((q 1 + q 2 + q 3) / (q 2 + q 3)) ^ 13 = 1 := by
      rw [← mul_pow, div_mul_div_cancel₀ u.ne', div_self v.ne', one_pow]
    have e4 : (q 1 + q 2) ^ 4 = ((q 1 + q 2) / q 2) ^ 4 * q 2 ^ 4 := by rw [← mul_pow, div_mul_cancel₀ _ h2.ne']
    rw [e4]
    calc ((q 2 + q 3) / (q 1 + q 2 + q 3)) ^ 13 * (((q 1 + q 2) / q 2) ^ 4 * q 2 ^ 4)
        < ((q 2 + q 3) / (q 1 + q 2 + q 3)) ^ 13 * (((q 1 + q 2 + q 3) / (q 2 + q 3)) ^ 13 * q 2 ^ 4) := by gcongr
      _ = q 2 ^ 4 := by rw [← mul_assoc, e3, one_mul]

#print axioms counts_decide_none
#print axioms counts_decide_some
#print axioms two_peaks

end Surpyval.NonparametricFourPieces
