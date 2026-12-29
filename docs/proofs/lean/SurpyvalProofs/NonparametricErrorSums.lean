import SurpyvalProofs.HazardAverages

/-!
# The squared error of an estimate that says `a k` while `k` of `n` units are left

The sums and integrals of Theorem 42 of `docs/proofs/nonparametric.rst`. `k` is binomial with the chance `s`, and over the whole curve
`s` is uniform between 0 and 1. The lives and the estimates themselves are in `NonparametricError.lean`.
-/

open MeasureTheory Set Filter Topology Real

namespace Surpyval.NonparametricErrorSums

open Surpyval.NP

/-! ## Integrals of binomial chances -/

lemma hasDeriv_binom_p (n m : ℕ) (hm : m ≤ n + 1) (p : ℝ) : HasDerivAt (fun p => binom (n + 1) p m)
    ((n + 1) * ((if m = 0 then 0 else binom n p (m - 1)) - if m = n + 1 then 0 else binom n p m)) p := by
  have h2 : HasDerivAt (fun p : ℝ => 1 - p) (-1) p := by simpa using (hasDerivAt_id p).const_sub 1
  have h := (((hasDerivAt_id p).pow m).const_mul ((n + 1).choose m : ℝ)).mul (h2.pow (n + 1 - m))
  simp only [binom]
  refine h.congr_deriv ?_
  simp only [Pi.pow_apply, id]
  rcases Nat.eq_zero_or_pos m with h0 | h0
  · subst h0
    simp
  · obtain ⟨j, rfl⟩ := Nat.exists_eq_succ_of_ne_zero h0.ne'
    rw [ite_eq_right (Nat.succ_ne_zero j)]
    simp only [Nat.succ_eq_add_one, Nat.add_sub_cancel, Nat.add_sub_add_right]
    have c1 : (((n + 1).choose (j + 1) : ℕ) : ℝ) * (j + 1) = (n + 1) * n.choose j := by
      have := Nat.add_one_mul_choose_eq n j; exact_mod_cast this.symm
    by_cases hj : j + 1 = n + 1
    · have : j = n := by omega
      subst this
      rw [ite_eq_left rfl]; push_cast; simp only [Nat.sub_self, pow_zero, Nat.cast_zero]
      linear_combination (p ^ j) * c1
    · rw [ite_eq_right hj]
      obtain ⟨d, hd⟩ : ∃ d, n - j = d + 1 := ⟨n - j - 1, by omega⟩
      have hd' : n - (j + 1) = d := by omega
      have c2 : (((n + 1).choose (j + 1) : ℕ) : ℝ) * (d + 1) = (n + 1) * n.choose (j + 1) := by
        have h3 := Nat.choose_mul_succ_eq n (j + 1)
        have : n + 1 - (j + 1) = d + 1 := by omega
        rw [this] at h3
        have : ((n.choose (j + 1) * (n + 1) : ℕ) : ℝ) = ((n + 1).choose (j + 1) * (d + 1) : ℕ) := by exact_mod_cast h3
        push_cast at this; linarith
      rw [hd, hd']; push_cast
      linear_combination (p ^ j * (1 - p) ^ (d + 1)) * c1 - (p ^ (j + 1) * (1 - p) ^ d) * c2

lemma continuous_binom (n k : ℕ) : Continuous fun s : ℝ => binom n s k := by unfold binom; fun_prop

/-- Every number of units left is as likely as any other, over the whole curve. -/
lemma integral_binom_p (n k : ℕ) (hk : k ≤ n) : ∫ s in (0 : ℝ)..1, binom n s k = 1 / (n + 1) := by
  have hn : (0 : ℝ) < n + 1 := by positivity
  -- the chance of at most `k` of `n + 1`
  have hd : ∀ l ≤ n, ∀ p : ℝ, HasDerivAt (fun p => ∑ m ∈ Finset.range (l + 1), binom (n + 1) p m) (-((n + 1) * binom n p l)) p := fun l hl p => by
    induction l with
    | zero =>
      have := hasDeriv_binom_p n 0 (Nat.zero_le _) p
      rw [ite_eq_left rfl, ite_eq_right (by omega)] at this
      simp only [zero_add, Finset.sum_range_one]
      exact this.congr_deriv (by ring)
    | succ l ih =>
      have h1 := (ih (by omega)).add (hasDeriv_binom_p n (l + 1) (by omega) p)
      have e : (fun p => ∑ m ∈ Finset.range (l + 1 + 1), binom (n + 1) p m) = fun p => (∑ m ∈ Finset.range (l + 1), binom (n + 1) p m) + binom (n + 1) p (l + 1) := by
        funext p; rw [Finset.sum_range_succ]
      rw [e]
      refine h1.congr_deriv ?_
      rw [ite_eq_right (Nat.succ_ne_zero l), ite_eq_right (by omega), Nat.add_sub_cancel]; ring
  have key := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := 0) (b := 1)
    (f := fun p => (∑ m ∈ Finset.range (k + 1), binom (n + 1) p m) / -(n + 1)) (f' := fun s => binom n s k)
    (fun p _ => ((hd k hk p).div_const _).congr_deriv (by field_simp)) ((continuous_binom n k).intervalIntegrable _ _)
  rw [key]
  have z1 : ∑ m ∈ Finset.range (k + 1), binom (n + 1) 1 m = 0 := Finset.sum_eq_zero fun m hm => by
    have := Finset.mem_range.1 hm
    rw [binom, sub_self, zero_pow (by omega), mul_zero]
  have z0 : ∑ m ∈ Finset.range (k + 1), binom (n + 1) 0 m = 1 := by
    rw [Finset.sum_eq_single 0 (fun m _ hm => by simp [binom, hm]) (by simp)]; simp [binom]
  rw [z1, z0]; field_simp; ring

lemma mul_binom (n k : ℕ) (s : ℝ) : s * binom n s k = (k + 1) / (n + 1) * binom (n + 1) s (k + 1) := by
  have c1 : (((n + 1).choose (k + 1) : ℕ) : ℝ) * (k + 1) = (n + 1) * n.choose k := by
    have := Nat.add_one_mul_choose_eq n k; exact_mod_cast this.symm
  have hn : (n : ℝ) + 1 ≠ 0 := by positivity
  rw [binom, binom, Nat.add_sub_add_right]; field_simp
  linear_combination -(s ^ (k + 1) * (1 - s) ^ (n - k)) * c1

lemma sq_mul_binom (n k : ℕ) (s : ℝ) : s ^ 2 * binom n s k = (k + 1) * (k + 2) / ((n + 1) * (n + 2)) * binom (n + 2) s (k + 2) := by
  have h1 := mul_binom n k s
  have h2 := mul_binom (n + 1) (k + 1) s
  push_cast at h2
  have hn : (n : ℝ) + 1 ≠ 0 := by positivity
  have hn2 : (n : ℝ) + 2 ≠ 0 := by positivity
  rw [show s ^ 2 * binom n s k = s * (s * binom n s k) by ring, h1, show s * ((↑k + 1) / (↑n + 1) * binom (n + 1) s (k + 1)) = (↑k + 1) / (↑n + 1) * (s * binom (n + 1) s (k + 1)) by ring, h2]
  rw [show (n : ℝ) + 1 + 1 = n + 2 by ring, show (k : ℝ) + 1 + 1 = k + 2 by ring]; field_simp

lemma integral_three {f g h : ℝ → ℝ} (hf : Continuous f) (hg : Continuous g) (hh : Continuous h) (a b c : ℝ) :
    ∫ s in (0 : ℝ)..1, (a * f s + (b * g s + c * h s)) = a * (∫ s in (0 : ℝ)..1, f s) + (b * (∫ s in (0 : ℝ)..1, g s) + c * ∫ s in (0 : ℝ)..1, h s) := by
  have i1 : IntervalIntegrable (fun s => a * f s) volume 0 1 := (hf.const_mul a).intervalIntegrable _ _
  have i2 : IntervalIntegrable (fun s => b * g s) volume 0 1 := (hg.const_mul b).intervalIntegrable _ _
  have i3 : IntervalIntegrable (fun s => c * h s) volume 0 1 := (hh.const_mul c).intervalIntegrable _ _
  rw [intervalIntegral.integral_add i1 (i2.add i3), intervalIntegral.integral_add i2 i3, intervalIntegral.integral_const_mul,
    intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul]

/-- The middle `m_k = (k + 1) / (n + 2)`. -/
noncomputable def middle (n k : ℕ) : ℝ := (k + 1) / (n + 2)

/-- The mean over the whole curve of the squared error of the estimate `a`. -/
noncomputable def meanError (n : ℕ) (a : ℕ → ℝ) : ℝ := ∫ s in (0 : ℝ)..1, ∑ k ∈ Finset.range (n + 1), binom n s k * (a k - s) ^ 2

lemma meanError_eq (n : ℕ) (a : ℕ → ℝ) : meanError n a = 1 / (n + 1) * ∑ k ∈ Finset.range (n + 1), (a k - middle n k) ^ 2 + 1 / (6 * (n + 2)) := by
  have hn : (n : ℝ) + 1 ≠ 0 := by positivity
  have hn2 : (n : ℝ) + 2 ≠ 0 := by positivity
  have hn3 : (n : ℝ) + 3 ≠ 0 := by positivity
  rw [meanError, intervalIntegral.integral_finsetSum fun k _ => (by have := continuous_binom n k; fun_prop : Continuous fun s : ℝ => binom n s k * (a k - s) ^ 2).intervalIntegrable _ _]
  have one : ∀ k ∈ Finset.range (n + 1), ∫ s in (0 : ℝ)..1, binom n s k * (a k - s) ^ 2 =
      1 / (n + 1) * (a k - middle n k) ^ 2 + 1 / (n + 1) * ((k + 1) * (k + 2) / ((n + 2) * (n + 3)) - (k + 1) ^ 2 / (n + 2) ^ 2) := fun k hk => by
    have hk := Finset.mem_range.1 hk
    have e : ∀ s : ℝ, binom n s k * (a k - s) ^ 2 = a k ^ 2 * binom n s k + (-(2 * a k * ((k + 1) / (n + 1))) * binom (n + 1) s (k + 1) + (k + 1) * (k + 2) / ((n + 1) * (n + 2)) * binom (n + 2) s (k + 2)) := fun s => by
      rw [← sq_mul_binom]; linear_combination -(2 * a k) * mul_binom n k s
    simp only [e]
    rw [integral_three (continuous_binom n k) (continuous_binom (n + 1) (k + 1)) (continuous_binom (n + 2) (k + 2)),
      integral_binom_p n k (by omega), integral_binom_p (n + 1) (k + 1) (by omega), integral_binom_p (n + 2) (k + 2) (by omega), middle]
    push_cast
    rw [show (n : ℝ) + 1 + 1 = n + 2 by ring, show (n : ℝ) + 2 + 1 = n + 3 by ring]
    field_simp; ring
  rw [Finset.sum_congr rfl one, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  congr 1
  -- the variances add up
  have s : ∀ m : ℕ, ∑ k ∈ Finset.range (m + 1), (((k : ℝ) + 1) * ((k : ℝ) + 2) / (((n : ℝ) + 2) * ((n : ℝ) + 3)) - ((k : ℝ) + 1) ^ 2 / ((n : ℝ) + 2) ^ 2) =
      ((m : ℝ) + 1) * (m + 2) * (m + 3) / 3 / ((n + 2) * (n + 3)) - (m + 1) * (m + 2) * (2 * m + 3) / 6 / (n + 2) ^ 2 := fun m => by
    induction m with
    | zero => rw [Finset.sum_range_one]; push_cast; field_simp; ring
    | succ m ih => rw [Finset.sum_range_succ, ih]; push_cast; field_simp; ring
  rw [s]; field_simp; ring

/-- **Theorem 42 (c)** in sums: no estimate that depends on `k` alone has a smaller mean error than `(k + 1) / (n + 2)`, whose error is
`1 / (6 (n + 2))`; and any other has a larger one. -/
lemma meanError_least (n : ℕ) (a : ℕ → ℝ) : meanError n (middle n) = 1 / (6 * (n + 2)) ∧ 1 / (6 * (n + 2)) ≤ meanError n a ∧
    (meanError n a = 1 / (6 * (n + 2)) → ∀ k ≤ n, a k = middle n k) := by
  have hn : (0 : ℝ) < 1 / (n + 1) := by positivity
  have nn : 0 ≤ ∑ k ∈ Finset.range (n + 1), (a k - middle n k) ^ 2 := Finset.sum_nonneg fun k _ => sq_nonneg _
  refine ⟨by rw [meanError_eq]; simp, by rw [meanError_eq]; linarith [mul_nonneg hn.le nn], fun h k hk => ?_⟩
  rw [meanError_eq] at h
  have h0 : ∑ k ∈ Finset.range (n + 1), (a k - middle n k) ^ 2 = 0 := (mul_eq_zero.1 (by linarith)).resolve_left hn.ne'
  have := (Finset.sum_eq_zero_iff_of_nonneg fun k _ => sq_nonneg _).1 h0 k (Finset.mem_range.2 (by omega))
  exact sub_eq_zero.1 (pow_eq_zero_iff (two_ne_zero)|>.1 this)

/-! ## Straight lines -/

/-- The page's sum for the line `(k + b) / (n + b)`. -/
lemma sum_line (n : ℕ) (b : ℝ) (hb : (n : ℝ) + b ≠ 0) : ∑ k ∈ Finset.range (n + 1), ((k + b) / (n + b) - middle n k) ^ 2 =
    (n + 1) / ((n + b) ^ 2 * (n + 2)) * (b ^ 2 * (n + 2) / 4 + (2 - b) ^ 2 * n / 12) := by
  have hn2 : (n : ℝ) + 2 ≠ 0 := by positivity
  have s : ∀ m : ℕ, ∑ k ∈ Finset.range (m + 1), (((2 - b) * k - ((1 - b) * n - b)) ^ 2) =
      (2 - b) ^ 2 * (m * (m + 1) * (2 * m + 1) / 6) - 2 * (2 - b) * ((1 - b) * n - b) * (m * (m + 1) / 2) + (m + 1) * ((1 - b) * n - b) ^ 2 := fun m => by
    induction m with
    | zero => simp; ring
    | succ m ih => rw [Finset.sum_range_succ, ih]; push_cast; ring
  have e : ∀ k ∈ Finset.range (n + 1), ((k + b) / (n + b) - middle n k) ^ 2 = 1 / ((n + b) * (n + 2)) ^ 2 * ((2 - b) * k - ((1 - b) * n - b)) ^ 2 := fun k _ => by
    rw [middle]; field_simp; ring
  rw [Finset.sum_congr rfl e, ← Finset.mul_sum, s]; field_simp; ring

/-- **Theorem 42 (a)** in sums, Kaplan and Meier's: `1 / (6 n)`. -/
lemma meanError_km {n : ℕ} (hn : 0 < n) : meanError n (fun k => k / n) = 1 / (6 * n) := by
  have h0 : (0 : ℝ) < n := Nat.cast_pos.2 hn
  rw [meanError_eq]
  have := sum_line n 0 (by linarith)
  simp only [add_zero] at this
  rw [this]; field_simp; ring

end Surpyval.NonparametricErrorSums
