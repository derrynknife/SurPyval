import SurpyvalProofs.NonparametricErrorFH

/-!
# With many units: the two squared errors at one age

Theorem 42 (b) of `docs/proofs/nonparametric.rst` in sums. At an age with the reliability `s`, `n^2` times Fleming and Harrington's mean
squared error less Kaplan and Meier's goes to `(1 - s) (1 - 5 s) / 4`.
-/

open Set Filter Topology Real

namespace Surpyval.NonparametricErrorLimit

open Surpyval.NP NonparametricErrorSums NonparametricErrorFH

/-- The mean of `g k`, `k` binomial. -/
noncomputable def mean (n : ℕ) (s : ℝ) (g : ℕ → ℝ) : ℝ := ∑ k ∈ Finset.range (n + 1), binom n s k * g k

lemma binom_nn {n k : ℕ} {s : ℝ} (h0 : 0 ≤ s) (h1 : s ≤ 1) : 0 ≤ binom n s k :=
  mul_nonneg (mul_nonneg (Nat.cast_nonneg _) (pow_nonneg h0 _)) (pow_nonneg (sub_nonneg.2 h1) _)

lemma mean_mono {n : ℕ} {s : ℝ} (h0 : 0 ≤ s) (h1 : s ≤ 1) {f g : ℕ → ℝ} (h : ∀ k ≤ n, f k ≤ g k) : mean n s f ≤ mean n s g :=
  Finset.sum_le_sum fun k hk => mul_le_mul_of_nonneg_left (h k (Nat.lt_succ_iff.1 (Finset.mem_range.1 hk))) (binom_nn h0 h1)

lemma mean_add (n : ℕ) (s : ℝ) (f g : ℕ → ℝ) : mean n s (fun k => f k + g k) = mean n s f + mean n s g := by
  simp only [mean, mul_add, Finset.sum_add_distrib]

lemma mean_mul (n : ℕ) (s c : ℝ) (f : ℕ → ℝ) : mean n s (fun k => c * f k) = c * mean n s f := by
  simp only [mean, Finset.mul_sum]; exact Finset.sum_congr rfl fun k _ => by ring

lemma mean_one (n : ℕ) (s : ℝ) : mean n s (fun _ => 1) = 1 := by simp only [mean, mul_one]; exact binom_sum n s

lemma mean_k (n : ℕ) (s : ℝ) : mean n s (fun k => (k : ℝ)) = n * s := binom_mean n s

lemma mean_kk (n : ℕ) (s : ℝ) : mean n s (fun k => (k : ℝ) ^ 2) = n * s * (1 - s) + (n * s) ^ 2 := by
  induction n with
  | zero => simp [mean, binom]
  | succ n ih =>
    have h := binom_succ n s fun k => (k : ℝ) ^ 2
    have e : ∀ k : ℕ, s * (((k + 1 : ℕ) : ℝ)) ^ 2 + (1 - s) * (k : ℝ) ^ 2 = (k : ℝ) ^ 2 + (2 * s * k + s * 1) := fun k => by push_cast; ring
    simp only [e] at h
    have h2 : mean (n + 1) s (fun k => (k : ℝ) ^ 2) = mean n s fun k => (k : ℝ) ^ 2 + (2 * s * k + s * 1) := h
    rw [h2, mean_add n s (fun k => (k : ℝ) ^ 2) fun k => 2 * s * k + s * 1, mean_add n s (fun k => 2 * s * (k : ℝ)) fun _ => s * 1, mean_mul, mean_mul, mean_one, mean_k, ih]
    push_cast; ring

/-- The mean squared error of a line `α k + β`. -/
lemma mean_line (n : ℕ) (s α β : ℝ) : mean n s (fun k => (α * k + β - s) ^ 2) = α ^ 2 * (n * s * (1 - s)) + (α * (n * s) + β - s) ^ 2 := by
  have e : (fun k : ℕ => (α * (k : ℝ) + β - s) ^ 2) = fun k : ℕ => α ^ 2 * (k : ℝ) ^ 2 + (2 * α * (β - s) * k + (β - s) ^ 2 * 1) := by funext k; ring
  rw [e, mean_add n s (fun k => α ^ 2 * (k : ℝ) ^ 2) fun k => 2 * α * (β - s) * k + (β - s) ^ 2 * 1, mean_add n s (fun k => 2 * α * (β - s) * (k : ℝ)) fun _ => (β - s) ^ 2 * 1,
    mean_mul, mean_mul, mean_mul, mean_one, mean_k, mean_kk]; ring

/-! ## How far `c_k` is from the line with `b = 1/2` -/

/-- `log ((1 + y) / (1 - y)) ≤ 2 y + (2 / 3) y^3 / (1 - y^2)`. -/
lemma log_ratio_le {y : ℝ} (h0 : 0 ≤ y) (h1 : y < 1) : log (1 + y) - log (1 - y) ≤ 2 * y + 2 / 3 * y ^ 3 / (1 - y ^ 2) := by
  let f : ℝ → ℝ := fun y => 2 * y + 2 / 3 * y ^ 3 / (1 - y ^ 2) - (log (1 + y) - log (1 - y))
  have hd : ∀ y ∈ Ico (0 : ℝ) 1, HasDerivAt f (4 / 3 * y ^ 4 / (1 - y ^ 2) ^ 2) y := fun y hy => by
    have p1 : 0 < 1 + y := by linarith [hy.1]
    have p2 : 0 < 1 - y := by linarith [hy.2]
    have p3 : 0 < 1 - y ^ 2 := by nlinarith [hy.1, hy.2]
    have a1 : HasDerivAt (fun y : ℝ => 2 / 3 * y ^ 3) (2 * y ^ 2) y := ((hasDerivAt_pow 3 y).const_mul (2 / 3)).congr_deriv (by norm_num; ring)
    have a2 : HasDerivAt (fun y : ℝ => 1 - y ^ 2) (-(2 * y)) y := ((hasDerivAt_pow 2 y).const_sub 1).congr_deriv (by norm_num)
    have a3 : HasDerivAt (fun y : ℝ => log (1 + y)) (1 / (1 + y)) y := ((hasDerivAt_id y).const_add 1).log p1.ne'
    have a4 : HasDerivAt (fun y : ℝ => log (1 - y)) (-1 / (1 - y)) y := ((hasDerivAt_id y).const_sub 1).log p2.ne'
    have a0 : HasDerivAt (fun y : ℝ => 2 * y) 2 y := by simpa using (hasDerivAt_id y).const_mul 2
    refine ((a0.add (a1.div a2 p3.ne')).sub (a3.sub a4)).congr_deriv ?_
    have e : 1 - y ^ 2 = (1 + y) * (1 - y) := by ring
    rw [e]; have := p1.ne'; have := p2.ne'
    field_simp; ring
  have mono : MonotoneOn f (Ico 0 1) := by
    apply monotoneOn_of_deriv_nonneg (convex_Ico 0 1) (fun y hy => (hd y hy).continuousAt.continuousWithinAt)
      (fun y hy => (hd y (interior_subset hy)).differentiableAt.differentiableWithinAt)
    intro y hy
    rw [(hd y (interior_subset hy)).deriv]; positivity
  have := mono ⟨le_rfl, one_pos⟩ ⟨h0, h1⟩ h0
  simp [f] at this; linarith

/-- One step: `log ((i + 1/2) / (i - 1/2)) - 1/i ≤ 3 / 20 (1 / i^2 - 1 / (i + 1)^2)`, for `i = k + 1`. -/
lemma step_log (k : ℕ) : log (((k : ℝ) + 1 + 1 / 2) / (k + 1 / 2)) - 1 / (k + 1) ≤ 3 / 20 * (1 / ((k : ℝ) + 1) ^ 2 - 1 / (k + 2) ^ 2) := by
  have hk : (0 : ℝ) ≤ k := Nat.cast_nonneg k
  set y : ℝ := 1 / (2 * (k + 1)) with hy
  have y0 : 0 < y := by positivity
  have y1 : y ≤ 1 / 2 := by rw [hy]; exact one_div_le_one_div_of_le (by norm_num) (by linarith)
  have e : ((k : ℝ) + 1 + 1 / 2) / (k + 1 / 2) = (1 + y) / (1 - y) := by
    have : 1 - y ≠ 0 := by linarith
    rw [hy] at this ⊢; rw [div_eq_div_iff (by positivity) this]; field_simp; ring
  rw [e, log_div (by linarith) (by linarith)]
  have h := log_ratio_le y0.le (by linarith)
  have e2 : 2 * y = 1 / (k + 1) := by rw [hy]; field_simp
  have b1 : 2 / 3 * y ^ 3 / (1 - y ^ 2) ≤ 8 / 9 * y ^ 3 := by
    rw [div_le_iff₀ (by nlinarith)]
    have p3 : 0 < y ^ 3 := by positivity
    have p2 : y ^ 2 ≤ 1 / 4 := by nlinarith
    nlinarith [mul_le_mul_of_nonneg_left p2 p3.le]
  have b2 : 8 / 9 * y ^ 3 ≤ 3 / 20 * (1 / ((k : ℝ) + 1) ^ 2 - 1 / (k + 2) ^ 2) := by
    rw [hy, div_sub_div _ _ (by positivity) (by positivity), div_pow, mul_div_assoc', mul_div_assoc', div_le_div_iff₀ (by positivity) (by positivity)]
    ring_nf; nlinarith [pow_nonneg hk 2, pow_nonneg hk 3, pow_nonneg hk 4, pow_nonneg hk 5, pow_nonneg hk 6]
  linarith

/-- `c_k` is at most `a_k e^{(3 / 20) / (k + 1)^2}`, with `a_k = (k + 1/2) / (n + 1/2)`. -/
lemma left_le_exp {n k : ℕ} (hk : k ≤ n) : left n k ≤ ((k : ℝ) + 1 / 2) / (n + 1 / 2) * exp (3 / 20 / ((k : ℝ) + 1) ^ 2) := by
  suffices left n k ≤ ((k : ℝ) + 1 / 2) / (n + 1 / 2) * exp (3 / 20 * (1 / ((k : ℝ) + 1) ^ 2 - 1 / ((n : ℝ) + 1) ^ 2)) by
    refine this.trans (mul_le_mul_of_nonneg_left (exp_le_exp.2 ?_) (by positivity))
    have : (0 : ℝ) ≤ 1 / ((n : ℝ) + 1) ^ 2 := by positivity
    have e : 3 / 20 / ((k : ℝ) + 1) ^ 2 = 3 / 20 * (1 / ((k : ℝ) + 1) ^ 2) := by ring
    rw [e]; linarith
  induction hk using Nat.decreasingInduction with
  | self => rw [left_self, sub_self, mul_zero, exp_zero, mul_one, div_self (by positivity)]
  | of_succ k _ ih =>
    rw [left_step]
    push_cast at ih
    have p : (0 : ℝ) < (k + 1 + 1 / 2) / (k + 1 / 2) := by positivity
    have st := exp_le_exp.2 (step_log k)
    rw [exp_sub, exp_log p, div_eq_mul_inv, ← exp_neg] at st
    have h2 : exp (-(1 / ((k : ℝ) + 1))) ≤ ((k : ℝ) + 1 / 2) / (k + 1 + 1 / 2) * exp (3 / 20 * (1 / ((k : ℝ) + 1) ^ 2 - 1 / (k + 2) ^ 2)) := by
      have := mul_le_mul_of_nonneg_left st (show (0 : ℝ) ≤ (k + 1 / 2) / (k + 1 + 1 / 2) by positivity)
      rwa [← mul_assoc, div_mul_div_cancel₀ (by positivity), div_self (by positivity), one_mul] at this
    refine (mul_le_mul ih h2 (exp_pos _).le (by positivity)).trans (le_of_eq ?_)
    rw [show ((k : ℝ) + 1 + 1 / 2) / (n + 1 / 2) * exp (3 / 20 * (1 / ((k : ℝ) + 1 + 1) ^ 2 - 1 / (n + 1) ^ 2)) * ((k + 1 / 2) / (k + 1 + 1 / 2) * exp (3 / 20 * (1 / ((k : ℝ) + 1) ^ 2 - 1 / (k + 2) ^ 2))) =
      ((k : ℝ) + 1 + 1 / 2) / (n + 1 / 2) * ((k + 1 / 2) / (k + 1 + 1 / 2)) * (exp (3 / 20 * (1 / ((k : ℝ) + 1 + 1) ^ 2 - 1 / (n + 1) ^ 2)) * exp (3 / 20 * (1 / ((k : ℝ) + 1) ^ 2 - 1 / (k + 2) ^ 2))) by ring, ← exp_add]
    congr 1
    · field_simp
    · congr 1; rw [show (k : ℝ) + 1 + 1 = k + 2 by ring]; ring

/-- `0 ≤ c_k - a_k ≤ 1 / (n (k + 1))`. -/
lemma left_near {n k : ℕ} (hn : 0 < n) (hk : k ≤ n) : 0 ≤ left n k - ((k : ℝ) + 1 / 2) / (n + 1 / 2) ∧ left n k - ((k : ℝ) + 1 / 2) / (n + 1 / 2) ≤ 1 / (n * (k + 1)) := by
  have n0 : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hk0 : (0 : ℝ) ≤ k := Nat.cast_nonneg k
  refine ⟨sub_nonneg.2 (left_between hk).1, ?_⟩
  set w : ℝ := 3 / 20 / ((k : ℝ) + 1) ^ 2 with hw
  have w0 : 0 ≤ w := by positivity
  have w1 : w ≤ 1 / 2 := by rw [hw, div_le_iff₀ (by positivity)]; nlinarith
  have h1 : exp w ≤ 1 + 2 * w := by
    have h2 := exp_bound_div_one_sub_of_interval w0 (by linarith)
    refine h2.trans ?_
    rw [div_le_iff₀ (by linarith)]; nlinarith
  have h3 := (left_le_exp hk).trans (mul_le_mul_of_nonneg_left h1 (show (0 : ℝ) ≤ (k + 1 / 2) / (n + 1 / 2) by positivity))
  have h4 : ((k : ℝ) + 1 / 2) / (n + 1 / 2) * (2 * w) ≤ 1 / (n * (k + 1)) := by
    rw [hw, div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by positivity)]
    have e : ((k : ℝ) + 1 / 2) * (2 * (3 / 20 / (k + 1) ^ 2)) * (n * (k + 1)) = 3 / 10 * n * ((k + 1 / 2) / (k + 1)) := by field_simp; ring
    rw [e]
    have : ((k : ℝ) + 1 / 2) / (k + 1) ≤ 1 := by rw [div_le_one (by positivity)]; linarith
    nlinarith
  linarith

/-- The mean of `1 / (k + 1)^2` is at most `2 / ((n + 1) (n + 2) s^2)`. -/
lemma mean_inverse (n : ℕ) {s : ℝ} (h0 : 0 < s) (h1 : s ≤ 1) : mean n s (fun k => 1 / ((k : ℝ) + 1) ^ 2) ≤ 2 / ((n + 1) * (n + 2) * s ^ 2) := by
  have le : mean n s (fun k => 1 / ((k : ℝ) + 1) ^ 2) ≤ mean n s fun k => 2 * (1 / ((k + 1) * (k + 2))) := mean_mono h0.le h1 fun k _ => by
    have : (0 : ℝ) ≤ k := Nat.cast_nonneg k
    rw [mul_one_div, div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith
  refine le.trans ?_
  rw [mean_mul]
  have e : ∀ k ∈ Finset.range (n + 1), binom n s k * (1 / (((k : ℝ) + 1) * (k + 2))) = 1 / ((n + 1) * (n + 2) * s ^ 2) * binom (n + 2) s (k + 2) := fun k _ => by
    have h := sq_mul_binom n k s
    have : binom n s k = (k + 1) * (k + 2) / ((n + 1) * (n + 2)) * binom (n + 2) s (k + 2) / s ^ 2 := by rw [← h]; field_simp
    rw [this]; field_simp
  rw [mean, Finset.sum_congr rfl e, ← Finset.mul_sum]
  have total : ∑ k ∈ Finset.range (n + 1), binom (n + 2) s (k + 2) ≤ 1 := by
    have := binom_sum (n + 2) s
    rw [Finset.sum_range_succ', Finset.sum_range_succ'] at this
    have a := binom_nn (n := n + 2) (k := 0) h0.le h1; have b := binom_nn (n := n + 2) (k := 0 + 1) h0.le h1
    linarith
  have p : (0 : ℝ) < 1 / ((n + 1) * (n + 2) * s ^ 2) := by positivity
  calc 2 * (1 / (((n : ℝ) + 1) * (n + 2) * s ^ 2) * ∑ k ∈ Finset.range (n + 1), binom (n + 2) s (k + 2)) ≤ 2 * (1 / ((n + 1) * (n + 2) * s ^ 2) * 1) := by gcongr
    _ = _ := by ring

/-- Kaplan and Meier's mean squared error. -/
lemma mean_km {n : ℕ} (hn : 0 < n) (s : ℝ) : mean n s (fun k => ((k : ℝ) / n - s) ^ 2) = s * (1 - s) / n := by
  have n0 : (n : ℝ) ≠ 0 := (Nat.cast_pos.2 hn).ne'
  have := mean_line n s (1 / n) 0
  have e : (fun k : ℕ => ((k : ℝ) / n - s) ^ 2) = fun k : ℕ => (1 / (n : ℝ) * k + 0 - s) ^ 2 := by funext k; ring
  rw [e, this]; field_simp; ring

/-- **Theorem 42 (b)** in sums. -/
lemma error_limit {s : ℝ} (h0 : 0 < s) (h1 : s < 1) :
    Tendsto (fun n : ℕ => (n : ℝ) ^ 2 * (mean n s (fun k => (left n k - s) ^ 2) - mean n s fun k => ((k : ℝ) / n - s) ^ 2)) atTop (𝓝 (1 / 4 * (1 - s) * (1 - 5 * s))) := by
  let a : ℕ → ℕ → ℝ := fun n k => ((k : ℝ) + 1 / 2) / (n + 1 / 2)
  -- the line in place of `c_k`
  have line : ∀ n : ℕ, mean n s (fun k => (a n k - s) ^ 2) = (n * s * (1 - s) + 1 / 4 * (1 - s) ^ 2) / (n + 1 / 2) ^ 2 := fun n => by
    have hn : (0 : ℝ) < n + 1 / 2 := by positivity
    have := mean_line n s (1 / (n + 1 / 2)) (1 / 2 / (n + 1 / 2))
    have e : (fun k : ℕ => (a n k - s) ^ 2) = fun k : ℕ => (1 / ((n : ℝ) + 1 / 2) * k + 1 / 2 / (n + 1 / 2) - s) ^ 2 := by funext k; simp only [a]; ring
    rw [e, this]; field_simp; ring
  have inv0 : Tendsto (fun n : ℕ => (1 : ℝ) / n) atTop (𝓝 0) := tendsto_one_div_atTop_nhds_zero_nat
  have L1 : Tendsto (fun n : ℕ => (n : ℝ) ^ 2 * (mean n s (fun k => (a n k - s) ^ 2) - mean n s fun k => ((k : ℝ) / n - s) ^ 2)) atTop (𝓝 (1 / 4 * (1 - s) * (1 - 5 * s))) := by
    have : Tendsto (fun n : ℕ => 1 / 4 * (1 - s) ^ 2 / (1 + 1 / 2 * (1 / (n : ℝ))) ^ 2 - s * (1 - s) * (1 + 1 / 4 * (1 / (n : ℝ))) / (1 + 1 / 2 * (1 / (n : ℝ))) ^ 2) atTop
        (𝓝 (1 / 4 * (1 - s) ^ 2 / (1 + 1 / 2 * 0) ^ 2 - s * (1 - s) * (1 + 1 / 4 * 0) / (1 + 1 / 2 * 0) ^ 2)) := by
      have d := ((inv0.const_mul (1 / 2)).const_add 1).pow 2
      exact (tendsto_const_nhds.div d (by norm_num)).sub (((inv0.const_mul (1 / 4)).const_add 1 |>.const_mul (s * (1 - s))).div d (by norm_num))
    have e : 1 / 4 * (1 - s) ^ 2 / (1 + 1 / 2 * 0) ^ 2 - s * (1 - s) * (1 + 1 / 4 * 0) / (1 + 1 / 2 * 0) ^ 2 = 1 / 4 * (1 - s) * (1 - 5 * s) := by ring
    rw [e] at this
    refine this.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with n hn
    have n0 : (0 : ℝ) < n := Nat.cast_pos.2 hn
    rw [line, mean_km hn]; field_simp; ring
  -- what the change of `c_k` for the line does
  have bound : ∀ n : ℕ, 0 < n → |(n : ℝ) ^ 2 * (mean n s (fun k => (left n k - s) ^ 2) - mean n s fun k => (a n k - s) ^ 2)| ≤
      (2 / s ^ 2) * (1 / n) ^ 2 + (2 / s ^ 2 + 1) * (1 / √n) := fun n hn => by
    have n0 : (0 : ℝ) < n := Nat.cast_pos.2 hn
    have n1 : (1 : ℝ) ≤ n := Nat.one_le_cast.2 hn
    have r0 : 0 < √(n : ℝ) := sqrt_pos.2 n0
    have rr : √(n : ℝ) * √(n : ℝ) = n := mul_self_sqrt n0.le
    set l : ℝ := n * √n with hl
    have l0 : 0 < l := by positivity
    -- the mean of `(c_k - a_k)^2`
    have D : mean n s (fun k => (left n k - a n k) ^ 2) ≤ 2 / s ^ 2 * (1 / n) ^ 4 := by
      have : mean n s (fun k => (left n k - a n k) ^ 2) ≤ mean n s fun k => 1 / (n : ℝ) ^ 2 * (1 / ((k : ℝ) + 1) ^ 2) := mean_mono h0.le h1.le fun k hk => by
        obtain ⟨c1, c2⟩ := left_near hn hk
        refine (pow_le_pow_left₀ c1 c2 2).trans (le_of_eq ?_); field_simp
      rw [mean_mul] at this
      refine this.trans ((mul_le_mul_of_nonneg_left (mean_inverse n h0 h1.le) (by positivity)).trans ?_)
      have e : 2 / s ^ 2 * (1 / (n : ℝ)) ^ 4 = 1 / (n : ℝ) ^ 2 * (2 / (n * n * s ^ 2)) := by field_simp
      rw [e]
      gcongr <;> linarith
    have E : mean n s (fun k => (a n k - s) ^ 2) ≤ 1 / n := by
      rw [line, div_le_div_iff₀ (by positivity) n0]
      nlinarith [mul_pos h0 (sub_pos.2 h1), sq_nonneg (s - 1 / 2), mul_pos n0 n0]
    have D0 : 0 ≤ mean n s fun k => (left n k - a n k) ^ 2 := Finset.sum_nonneg fun k _ => mul_nonneg (binom_nn h0.le h1.le) (sq_nonneg _)
    -- the cross term, by `2 x y ≤ l x^2 + y^2 / l`
    have cross : |mean n s (fun k => (left n k - s) ^ 2) - mean n s (fun k => (a n k - s) ^ 2)| ≤ (1 + l) * mean n s (fun k => (left n k - a n k) ^ 2) + 1 / l * mean n s fun k => (a n k - s) ^ 2 := by
      have e : mean n s (fun k => (left n k - s) ^ 2) - mean n s (fun k => (a n k - s) ^ 2) = mean n s fun k => (left n k - s) ^ 2 + -1 * (a n k - s) ^ 2 := by
        rw [mean_add n s (fun k => (left n k - s) ^ 2) fun k => -1 * (a n k - s) ^ 2, mean_mul]; ring
      have e2 : (1 + l) * mean n s (fun k => (left n k - a n k) ^ 2) + 1 / l * mean n s (fun k => (a n k - s) ^ 2) = mean n s fun k => (1 + l) * (left n k - a n k) ^ 2 + 1 / l * (a n k - s) ^ 2 := by
        rw [mean_add n s (fun k => (1 + l) * (left n k - a n k) ^ 2) fun k => 1 / l * (a n k - s) ^ 2, mean_mul, mean_mul]
      rw [e, e2]
      refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ => ?_)
      rw [abs_mul, abs_of_nonneg (binom_nn h0.le h1.le)]
      refine mul_le_mul_of_nonneg_left ?_ (binom_nn h0.le h1.le)
      set x := left n k - a n k
      set y := a n k - s
      have ex : left n k - s = x + y := by simp only [x, y]; ring
      have am : 2 * |x * y| ≤ l * x ^ 2 + 1 / l * y ^ 2 := by
        have h2 : 0 ≤ 1 / l * (l * |x| - |y|) ^ 2 := by positivity
        have h3 : 1 / l * (l * |x| - |y|) ^ 2 = l * x ^ 2 + 1 / l * y ^ 2 - 2 * |x * y| := by
          rw [abs_mul, ← sq_abs x, ← sq_abs y]; field_simp; ring
        linarith
      show |(left n k - s) ^ 2 + -1 * y ^ 2| ≤ (1 + l) * x ^ 2 + 1 / l * y ^ 2
      rw [ex, show (x + y) ^ 2 + -1 * y ^ 2 = x ^ 2 + 2 * (x * y) by ring]
      calc |x ^ 2 + 2 * (x * y)| ≤ |x ^ 2| + |2 * (x * y)| := abs_add_le _ _
        _ = x ^ 2 + 2 * |x * y| := by rw [abs_of_nonneg (sq_nonneg x), abs_mul, abs_two]
        _ ≤ _ := by linarith
    rw [abs_mul, abs_of_pos (by positivity : (0 : ℝ) < (n : ℝ) ^ 2)]
    have t1 : (1 + l) * mean n s (fun k => (left n k - a n k) ^ 2) + 1 / l * mean n s (fun k => (a n k - s) ^ 2) ≤ (1 + l) * (2 / s ^ 2 * (1 / n) ^ 4) + 1 / l * (1 / n) := by gcongr
    refine (mul_le_mul_of_nonneg_left (cross.trans t1) (by positivity)).trans (le_of_eq ?_)
    have e3 : (n : ℝ) ^ 2 * (l * (2 / s ^ 2 * (1 / n) ^ 4)) = 2 / s ^ 2 * (1 / √n) := by
      rw [hl]; field_simp; nlinarith [rr]
    have e4 : (n : ℝ) ^ 2 * (1 / l * (1 / n)) = 1 / √n := by rw [hl]; field_simp
    have e5 : (n : ℝ) ^ 2 * (1 * (2 / s ^ 2 * (1 / n) ^ 4)) = 2 / s ^ 2 * (1 / n) ^ 2 := by field_simp
    calc (n : ℝ) ^ 2 * ((1 + l) * (2 / s ^ 2 * (1 / n) ^ 4) + 1 / l * (1 / n)) = (n : ℝ) ^ 2 * (1 * (2 / s ^ 2 * (1 / n) ^ 4)) + (n : ℝ) ^ 2 * (l * (2 / s ^ 2 * (1 / n) ^ 4)) + (n : ℝ) ^ 2 * (1 / l * (1 / n)) := by ring
      _ = _ := by rw [e3, e4, e5]; ring
  have L2 : Tendsto (fun n : ℕ => (n : ℝ) ^ 2 * (mean n s (fun k => (left n k - s) ^ 2) - mean n s fun k => (a n k - s) ^ 2)) atTop (𝓝 0) := by
    have r : Tendsto (fun n : ℕ => 1 / √(n : ℝ)) atTop (𝓝 0) := by
      simp only [one_div]
      exact tendsto_inv_atTop_zero.comp (tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop)
    have up : Tendsto (fun n : ℕ => (2 / s ^ 2) * (1 / (n : ℝ)) ^ 2 + (2 / s ^ 2 + 1) * (1 / √(n : ℝ))) atTop (𝓝 0) := by
      have := ((inv0.pow 2).const_mul (2 / s ^ 2)).add (r.const_mul (2 / s ^ 2 + 1))
      simpa using this
    refine squeeze_zero_norm' ?_ up
    filter_upwards [eventually_gt_atTop 0] with n hn
    rw [Real.norm_eq_abs]; exact bound n hn
  have := L2.add L1
  rw [zero_add] at this
  exact this.congr fun n => by ring

end Surpyval.NonparametricErrorLimit
