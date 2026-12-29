import SurpyvalProofs.NonparametricErrorSums

/-!
# Fleming and Harrington's estimate while `k` of `n` units are left

For Theorem 42 (a) of `docs/proofs/nonparametric.rst`: `c_k = exp (H_k - H_n)` lies between the lines with `b = 1/2` and `b = 0.582`, and
its mean squared error over the whole curve is below Kaplan and Meier's.
-/

open Set Filter Topology Real

namespace Surpyval.NonparametricErrorFH

open Surpyval.NP NonparametricErrorSums

/-- `1 + 1/2 + ... + 1/k`. -/
noncomputable def harm (k : ℕ) : ℝ := ∑ i ∈ Finset.range k, 1 / ((i : ℝ) + 1)

/-- The page's `c_k`. -/
noncomputable def left (n k : ℕ) : ℝ := exp (harm k - harm n)

lemma left_self (n : ℕ) : left n n = 1 := by simp [left]

lemma left_step (n k : ℕ) : left n k = left n (k + 1) * exp (-(1 / ((k : ℝ) + 1))) := by
  rw [left, left, ← exp_add]; congr 1
  rw [show harm (k + 1) = harm k + 1 / ((k : ℝ) + 1) from Finset.sum_range_succ _ _]; ring

/-! ## One factor between two lines -/

/-- `e^x ≤ (2 + x) / (2 - x)`. -/
lemma exp_le_half {x : ℝ} (hx : 0 ≤ x) : (2 - x) * exp x ≤ 2 + x := by
  have hd : ∀ y : ℝ, HasDerivAt (fun y => (2 - y) * exp y - (2 + y)) ((1 - y) * exp y - 1) y := fun y =>
    ((((hasDerivAt_id y).const_sub 2).mul (hasDerivAt_exp y)).sub ((hasDerivAt_id y).const_add 2)).congr_deriv (by simp; ring)
  have anti : AntitoneOn (fun y => (2 - y) * exp y - (2 + y)) (Ici 0) := by
    apply antitoneOn_of_deriv_nonpos (convex_Ici 0) (fun y _ => (hd y).continuousAt.continuousWithinAt) (fun y _ => (hd y).differentiableAt.differentiableWithinAt)
    intro y _
    rw [(hd y).deriv]
    have h1 := add_one_le_exp (-y)
    have h2 : exp (-y) * exp y = 1 := by rw [← exp_add]; simp
    have h3 := mul_le_mul_of_nonneg_right h1 (exp_pos y).le
    linarith
  have := anti (mem_Ici.2 le_rfl) (mem_Ici.2 hx) hx
  simp at this; linarith

/-- The factor `e^{-1/i}` is at least that of the line with `b = 1/2`. -/
lemma factor_ge (k : ℕ) : ((k : ℝ) + 1 / 2) / (k + 1 + 1 / 2) ≤ exp (-(1 / ((k : ℝ) + 1))) := by
  have hk : (0 : ℝ) < k + 1 := by positivity
  have h := exp_le_half (x := 1 / ((k : ℝ) + 1)) (by positivity)
  have hE := exp_pos (1 / ((k : ℝ) + 1))
  rw [exp_neg, div_le_iff₀ (by positivity), inv_mul_eq_div, le_div_iff₀ hE]
  have h2 := mul_le_mul_of_nonneg_left h hk.le
  have e1 : ((k : ℝ) + 1) * ((2 - 1 / (k + 1)) * exp (1 / (k + 1))) = 2 * ((k + 1 / 2) * exp (1 / (k + 1))) := by
    have : ((k : ℝ) + 1) * (1 / (k + 1)) = 1 := by field_simp
    linear_combination -(exp (1 / ((k : ℝ) + 1))) * this
  have e2 : ((k : ℝ) + 1) * (2 + 1 / (k + 1)) = 2 * (k + 1 + 1 / 2) := by field_simp
  rw [e1, e2] at h2; linarith

/-- And at most that of the line with `b = 0.582`. (The page's `β` is `1 / (e - 1) = 0.58197...`.) -/
lemma factor_le (k : ℕ) : exp (-(1 / ((k : ℝ) + 1))) ≤ ((k : ℝ) + 0.582) / (k + 1 + 0.582) := by
  have hk : (0 : ℝ) ≤ k := Nat.cast_nonneg k
  rcases Nat.eq_zero_or_pos k with h0 | h0
  · subst h0
    have := exp_neg_one_lt_d9
    norm_num at this ⊢; linarith
  · have h1 : (1 : ℝ) ≤ k := Nat.one_le_cast.2 h0
    set x := 1 / ((k : ℝ) + 1) with hx
    have x0 : 0 < x := by positivity
    have x1 : x ≤ 1 / 2 := by rw [hx]; exact one_div_le_one_div_of_le (by norm_num) (by linarith)
    have hkx : (k : ℝ) = 1 / x - 1 := by rw [hx]; field_simp; ring
    -- `e^x` is above its series
    have hE : 1 + x + x ^ 2 / 2 + x ^ 3 / 6 ≤ exp x := by
      have := sum_le_exp_of_nonneg x0.le 4
      simp [Finset.sum_range_succ, Nat.factorial] at this; linarith
    have key : (1 + (0.582 : ℝ) * x) ≤ (1 - x + 0.582 * x) * exp x := by
      have h2 : (0 : ℝ) ≤ 1 - x + 0.582 * x := by nlinarith
      refine le_trans ?_ (mul_le_mul_of_nonneg_left hE h2)
      nlinarith [pow_pos x0 2, pow_pos x0 3, pow_pos x0 4, mul_nonneg (pow_pos x0 2).le (sub_nonneg.2 x1), mul_nonneg (pow_pos x0 3).le (sub_nonneg.2 x1)]
    rw [exp_neg, le_div_iff₀ (by positivity), inv_mul_eq_div, div_le_iff₀ (exp_pos x)]
    have e1 : (k : ℝ) + 1 + 0.582 = 1 / x * (1 + 0.582 * x) := by rw [hkx]; field_simp; ring
    have e2 : ((k : ℝ) + 0.582) * exp x = 1 / x * ((1 - x + 0.582 * x) * exp x) := by rw [hkx]; field_simp
    rw [e1, e2]; exact mul_le_mul_of_nonneg_left key (by positivity)

/-- `c_k` between the two lines. -/
lemma left_between {n k : ℕ} (hk : k ≤ n) : ((k : ℝ) + 1 / 2) / (n + 1 / 2) ≤ left n k ∧ left n k ≤ ((k : ℝ) + 0.582) / (n + 0.582) := by
  induction hk using Nat.decreasingInduction with
  | self =>
    rw [left_self, div_self (by positivity), div_self (by positivity)]; exact ⟨le_rfl, le_rfl⟩
  | of_succ k _ ih =>
    rw [left_step]
    push_cast at ih
    have hk0 : (0 : ℝ) ≤ k := Nat.cast_nonneg k
    constructor
    · calc ((k : ℝ) + 1 / 2) / (n + 1 / 2) = ((k : ℝ) + 1 + 1 / 2) / (n + 1 / 2) * (((k : ℝ) + 1 / 2) / (k + 1 + 1 / 2)) := by field_simp
        _ ≤ _ := mul_le_mul ih.1 (factor_ge k) (by positivity) (exp_pos _).le
    · calc left n (k + 1) * exp (-(1 / ((k : ℝ) + 1))) ≤ ((k : ℝ) + 1 + 0.582) / (n + 0.582) * (((k : ℝ) + 0.582) / (k + 1 + 0.582)) :=
          mul_le_mul ih.2 (factor_le k) (exp_pos _).le (by positivity)
        _ = _ := by field_simp

/-! ## The sums -/

/-- `u (M - u)` over the whole numbers until `q ≤ M < q + 1` adds to at most `M^3 / 6`. -/
lemma sum_hill (q : ℕ) (z : ℝ) (h0 : 0 ≤ z) : ∑ u ∈ Finset.range (q + 1), (u : ℝ) * (q + z - u) ≤ (q + z) ^ 3 / 6 := by
  have s : ∀ m : ℕ, ∑ u ∈ Finset.range (m + 1), (u : ℝ) * (q + z - u) = (q + z) * (m * (m + 1) / 2) - m * (m + 1) * (2 * m + 1) / 6 := fun m => by
    induction m with
    | zero => simp
    | succ m ih => rw [Finset.sum_range_succ, ih]; push_cast; ring
  rw [s]
  have hq : (0 : ℝ) ≤ q := Nat.cast_nonneg q
  have : 0 ≤ (q : ℝ) * (3 * z ^ 2 - 3 * z + 1) + z ^ 3 := add_nonneg (mul_nonneg hq (by nlinarith [sq_nonneg (2 * z - 1)])) (pow_nonneg h0 3)
  nlinarith

/-- The same with the terms below 0 left out, over all `u` until `n`. -/
lemma sum_hill_max (n : ℕ) (hn : 0 < n) : ∑ u ∈ Finset.range (n + 1), max ((u : ℝ) * ((2 * n + 1) / 3 - u)) 0 ≤ ((2 * (n : ℝ) + 1) / 3) ^ 3 / 6 := by
  set M := (2 * (n : ℝ) + 1) / 3 with hM
  have hn1 : (1 : ℝ) ≤ n := Nat.one_le_cast.2 hn
  have M0 : 0 ≤ M := by rw [hM]; positivity
  set q := ⌊M⌋₊ with hq
  have q1 : (q : ℝ) ≤ M := Nat.floor_le M0
  have q2 : M < q + 1 := Nat.lt_floor_add_one M
  have qn : q ≤ n := by
    have : (q : ℝ) ≤ n := q1.trans (by rw [hM]; linarith)
    exact_mod_cast this
  have h := sum_hill q (M - q) (by linarith)
  rw [add_sub_cancel] at h
  refine le_trans (le_of_eq ?_) h
  rw [← Finset.sum_subset (Finset.range_mono (show q + 1 ≤ n + 1 by omega)) fun u _ hu => ?_]
  · refine Finset.sum_congr rfl fun u hu => max_eq_left (mul_nonneg (Nat.cast_nonneg u) ?_)
    have : (u : ℝ) ≤ q := by exact_mod_cast Nat.lt_succ_iff.1 (Finset.mem_range.1 hu)
    linarith
  · have hu : q + 1 ≤ u := not_lt.1 (Finset.mem_range.not.1 hu)
    have : (q : ℝ) + 1 ≤ u := by exact_mod_cast hu
    exact max_eq_right (mul_nonpos_of_nonneg_of_nonpos (Nat.cast_nonneg u) (by linarith))

/-- **Theorem 42 (a)** in sums, Fleming and Harrington's. -/
lemma meanError_fh {n : ℕ} (hn : 0 < n) : meanError n (left n) < 1 / (6 * n) - 0.82 / (6 * n * (2 * n + 1)) := by
  have n0 : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have n1 : (1 : ℝ) ≤ n := Nat.one_le_cast.2 hn
  set N : ℝ := n + 1 / 2 with hN
  have N0 : 0 < N := by positivity
  set δ : ℝ := 0.082 with hδ
  let A : ℕ → ℝ := fun k => (k + 1 / 2) / N - middle n k
  let ε : ℕ → ℝ := fun k => δ * (n - k) / (N * (n + 0.582))
  -- each square
  have sq : ∀ k ∈ Finset.range (n + 1), (left n k - middle n k) ^ 2 ≤ A k ^ 2 + ε k ^ 2 + 3 * δ / (N ^ 2 * (n + 0.582) * (n + 2)) * max (((n - k : ℕ) : ℝ) * ((2 * n + 1) / 3 - ((n - k : ℕ) : ℝ))) 0 := fun k hk => by
    have hk : k ≤ n := Nat.lt_succ_iff.1 (Finset.mem_range.1 hk)
    have hkn : (k : ℝ) ≤ n := Nat.cast_le.2 hk
    obtain ⟨h1, h2⟩ := left_between hk
    have e0 : 0 ≤ left n k - (k + 1 / 2) / N := sub_nonneg.2 h1
    have e1 : left n k - (k + 1 / 2) / N ≤ ε k := by
      have : ((k : ℝ) + 0.582) / (n + 0.582) - (k + 1 / 2) / N = ε k := by simp only [ε, hN, hδ]; field_simp; ring
      linarith
    have ε0 : 0 ≤ ε k := e0.trans e1
    set e := left n k - (k + 1 / 2) / N
    have s1 : left n k - middle n k = A k + e := by simp only [A, e]; ring
    have cross : 2 * A k * e ≤ 2 * max (A k) 0 * ε k := by
      rcases le_total (A k) 0 with h | h
      · rw [max_eq_right h]; nlinarith
      · rw [max_eq_left h]; nlinarith
    have c2 : 2 * max (A k) 0 * ε k = 3 * δ / (N ^ 2 * (n + 0.582) * (n + 2)) * max (((n - k : ℕ) : ℝ) * ((2 * n + 1) / 3 - ((n - k : ℕ) : ℝ))) 0 := by
      have a1 : A k = 3 / (2 * N * (n + 2)) * ((2 * n + 1) / 3 - ((n - k : ℕ) : ℝ)) := by
        simp only [A, middle, hN]; rw [Nat.cast_sub hk]; field_simp; ring
      have c0 : 0 ≤ 3 / (2 * N * ((n : ℝ) + 2)) := by positivity
      have u0 : (0 : ℝ) ≤ ((n - k : ℕ) : ℝ) := Nat.cast_nonneg _
      have a2 : max (A k) 0 = 3 / (2 * N * (n + 2)) * max ((2 * n + 1) / 3 - ((n - k : ℕ) : ℝ)) 0 := by
        rw [a1, mul_max_of_nonneg _ _ c0, mul_zero]
      have a3 : max (((n - k : ℕ) : ℝ) * ((2 * n + 1) / 3 - ((n - k : ℕ) : ℝ))) 0 = ((n - k : ℕ) : ℝ) * max ((2 * n + 1) / 3 - ((n - k : ℕ) : ℝ)) 0 := by
        rw [mul_max_of_nonneg _ _ u0, mul_zero]
      rw [a2, a3]; simp only [ε]; rw [← Nat.cast_sub hk]; field_simp
    have : e ^ 2 ≤ ε k ^ 2 := pow_le_pow_left₀ e0 e1 2
    rw [s1]; nlinarith
  have total := Finset.sum_le_sum sq
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum] at total
  -- the three sums
  have S1 : ∑ k ∈ Finset.range (n + 1), A k ^ 2 = (n + 1) / (N ^ 2 * (n + 2)) * ((1 / 2) ^ 2 * (n + 2) / 4 + (2 - 1 / 2) ^ 2 * n / 12) := sum_line n (1 / 2) N0.ne'
  have S2 : ∑ k ∈ Finset.range (n + 1), ε k ^ 2 = δ ^ 2 / (N * (n + 0.582)) ^ 2 * (n * (n + 1) * (2 * n + 1) / 6) := by
    have e : ∀ k ∈ Finset.range (n + 1), ε k ^ 2 = δ ^ 2 / (N * (n + 0.582)) ^ 2 * (n - k) ^ 2 := fun k _ => by simp only [ε]; rw [div_pow, mul_pow]; ring
    have s : ∀ m : ℕ, ∑ k ∈ Finset.range (m + 1), ((n : ℝ) - k) ^ 2 = (m + 1) * n ^ 2 - n * (m * (m + 1)) + m * (m + 1) * (2 * m + 1) / 6 := fun m => by
      induction m with
      | zero => simp
      | succ m ih => rw [Finset.sum_range_succ, ih]; push_cast; ring
    rw [Finset.sum_congr rfl e, ← Finset.mul_sum, s]; ring
  have S3 : ∑ k ∈ Finset.range (n + 1), max (((n - k : ℕ) : ℝ) * ((2 * n + 1) / 3 - ((n - k : ℕ) : ℝ))) 0 ≤ ((2 * (n : ℝ) + 1) / 3) ^ 3 / 6 := by
    have := Finset.sum_range_reflect (fun u : ℕ => max ((u : ℝ) * ((2 * n + 1) / 3 - u)) 0) (n + 1)
    simp only [Nat.add_sub_cancel] at this
    rw [this]; exact sum_hill_max n hn
  have c3 : 0 ≤ 3 * δ / (N ^ 2 * (n + 0.582) * (n + 2)) := by positivity
  have total := total.trans (add_le_add le_rfl (mul_le_mul_of_nonneg_left S3 c3))
  rw [S1, S2] at total
  -- against `G`
  set G : ℝ := (n + 1) / (6 * n * (2 * n + 1)) with hG
  have G0 : 0 < G := by positivity
  have T2 : δ ^ 2 / (N * (n + 0.582)) ^ 2 * (n * (n + 1) * (2 * n + 1) / 6) ≤ 4 * δ ^ 2 * G := by
    have e : δ ^ 2 / (N * (n + 0.582)) ^ 2 * (n * (n + 1) * (2 * n + 1) / 6) = 4 * δ ^ 2 * G * (n ^ 2 / (n + 0.582) ^ 2) := by
      rw [hG, hN]; field_simp; ring
    rw [e]
    refine mul_le_of_le_one_right (by positivity) ((div_le_one (by positivity)).2 (by nlinarith))
  have T3 : 3 * δ / (N ^ 2 * (n + 0.582) * (n + 2)) * (((2 * (n : ℝ) + 1) / 3) ^ 3 / 6) ≤ 16 * δ / 9 * G := by
    have e : 3 * δ / (N ^ 2 * (n + 0.582) * (n + 2)) * (((2 * (n : ℝ) + 1) / 3) ^ 3 / 6) = 16 * δ / 9 * G * (n * N ^ 2 / ((n + 0.582) * (n + 1) * (n + 2))) := by
      rw [hG, hN]; field_simp; ring
    rw [e]
    refine mul_le_of_le_one_right (by positivity) ((div_le_one (by positivity)).2 ?_)
    rw [hN]; nlinarith [mul_pos n0 n0]
  have small : 4 * δ ^ 2 * G + 16 * δ / 9 * G < 0.18 * G := by
    have : 4 * δ ^ 2 + 16 * δ / 9 < 0.18 := by rw [hδ]; norm_num
    nlinarith
  have line : (n + 1) / (N ^ 2 * ((n : ℝ) + 2)) * ((1 / 2) ^ 2 * (n + 2) / 4 + (2 - 1 / 2) ^ 2 * n / 12) = (n + 1) / (3 * n * (n + 2)) - G := by
    rw [hG, hN]; field_simp; ring
  rw [line] at total
  have fin : ∑ k ∈ Finset.range (n + 1), (left n k - middle n k) ^ 2 < (n + 1) / (3 * n * (n + 2)) - 0.82 * G := by linarith
  rw [meanError_eq]
  have := mul_lt_mul_of_pos_left fin (show (0 : ℝ) < 1 / (n + 1) by positivity)
  have e : 1 / ((n : ℝ) + 1) * ((n + 1) / (3 * n * (n + 2)) - 0.82 * G) + 1 / (6 * (n + 2)) = 1 / (6 * n) - 0.82 / (6 * n * (2 * n + 1)) := by
    rw [hG]; field_simp; ring
  linarith

end Surpyval.NonparametricErrorFH
