import SurpyvalProofs.EquivalenceBest

/-!
# Two best answers

`docs/proofs/equivalence_ageing.rst`, Theorem 4b: 20 failures at the readings `(1, 1)`, one at `(0, 1000)` and one at `(1000, 0)`. For a Weibull, a LogNormal and a LogLogistic the best answer is at some `k` other than 1, and so there is another at `1 / k`.
-/

open Real Set Filter Topology

namespace Surpyval.EquivalenceTwoBest

open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsFit Surpyval.EquivalenceModel Surpyval.EquivalenceExists Surpyval.EquivalenceBest

/-- The data. -/
def few : Data (Fin 3) := ⟨![.failedAt (1, 1), .failedAt (0, 1000), .failedAt (1000, 0)], ![20, 1, 1]⟩

/-- A best answer has this `k`. -/
def BestAt (K : Law) {ι : Type*} [Fintype ι] (D : Data ι) (k : ℝ) : Prop :=
  0 ≤ k ∧ ∃ a b, 0 < b ∧ ∀ k', 0 ≤ k' → ∀ a' b', 0 < b' → D.lik K (clock k') a' b' ≤ D.lik K (clock k) a b

variable {K : Law}

lemma few_lik (k a b : ℝ) : few.lik K (clock k) a b = dens K a b (1 + k) ^ (20 : ℝ) * dens K a b (k * 1000) * dens K a b 1000 := by
  simp [Data.lik, Fin.prod_univ_three, few, Row.term, clock]

lemma few_legal : few.Legal where
  rows i := by fin_cases i <;> simp [few, Row.Legal, Used] <;> norm_num
  weights i := by fin_cases i <;> simp [few]

/-- From `k` to `1 / k`: all ages divided by `k`, and the two far units change places. -/
lemma few_turn {k : ℝ} (hk : 0 < k) (a b : ℝ) : few.lik K (clock (1 / k)) (a + b * log (1 / k)) b = few.lik K (clock k) a b := by
  have h := fun T => dens_scale (K := K) (a := a) (b := b) (T := T) (one_div_pos.2 hk)
  rw [few_lik, few_lik]
  have e1 : 1 + 1 / k = 1 / k * (1 + k) := by field_simp; ring
  have e2 : (1000 : ℝ) = 1 / k * (k * 1000) := by field_simp
  rw [e1, h, h]
  conv_lhs => rw [show dens K (a + b * log (1 / k)) b 1000 = dens K (a + b * log (1 / k)) b (1 / k * (k * 1000)) by rw [← e2], h]
  ring

lemma best_turn {k : ℝ} (hk : 0 < k) (h : BestAt K few k) : BestAt K few (1 / k) := by
  obtain ⟨_, a, b, hb, hm⟩ := h
  exact ⟨by positivity, _, b, hb, fun k' hk' a' b' hb' => by rw [few_turn hk]; exact hm k' hk' a' b' hb'⟩

/-- There is a best answer. -/
lemma few_best (K : Law) : ∃ k, BestAt K few k := by
  have h : Best K few univ := by
    refine (two_clocks_best_iff few_legal ⟨0, (1, 1), rfl⟩ ⟨⟨0, (1, 1), .inl rfl, one_pos⟩, 0, (1, 1), .inl rfl, one_pos⟩).2 ⟨?_, ⟨fun h => ?_, fun h => ?_⟩,
      two_clocks_third_of_itself few_legal (e := 2) (r := (1000, 0)) rfl rfl ⟨1, mem_univ _, one_pos⟩⟩
    · rintro ⟨t, _, T, _, h⟩
      have h0 : age t (1, 1) = T := h 0
      have h1 : age t (0, 1000) = T := h 1
      have h2 : age t (1000, 0) = T := h 2
      simp only [age] at h0 h1 h2; linarith
    · have := h 0 (1, 1) rfl; norm_num at this
    · have := h 0 (1, 1) rfl; norm_num at this
  obtain ⟨k, hk, a, b, _, hb, hm⟩ := h
  exact ⟨k, hk, a, b, hb, fun k' hk' a' b' hb' => hm k' hk' a' b' (mem_univ _) hb'⟩

/-- It is enough that at `k = 1 / 999` something is better than anything at `k = 1`: in the logs of the ages, 21 points at 0 and one at `log 999` against 20 at 0 and two at `log 500`; `x` is the shape times that length. -/
lemma two_best (h : ∃ w' x', 0 < x' ∧ ∀ w x, 0 < x → 22 * log x + 20 * K.h w + 2 * K.h (w + x) + 22 * log (9 / 8) < 22 * log x' + 21 * K.h w' + K.h (w' + x')) :
    ∃ k, 0 < k ∧ k ≠ 1 ∧ BestAt K few k ∧ BestAt K few (1 / k) := by
  obtain ⟨k, hb⟩ := few_best K
  have big : ∀ {T a b : ℝ}, 0 < T → 0 < b → 0 < dens K a b T ∧ log (dens K a b T) = log b + K.h (b * log T - a) := fun {T a b} hT hb => by
    rw [dens, ite_eq_left hT]
    exact ⟨mul_pos hb (K.phi_pos _), by rw [log_mul hb.ne' (K.phi_pos _).ne', Law.phi, log_exp]⟩
  have logs : ∀ {k a b : ℝ}, 0 < k → 0 < b → 0 < few.lik K (clock k) a b ∧
      log (few.lik K (clock k) a b) = 22 * log b + 20 * K.h (b * log (1 + k) - a) + K.h (b * log (k * 1000) - a) + K.h (b * log 1000 - a) := fun {k a b} hk hb => by
    obtain ⟨p1, l1⟩ := big (a := a) (by linarith : 0 < 1 + k) hb
    obtain ⟨p2, l2⟩ := big (a := a) (by linarith : 0 < k * 1000) hb
    obtain ⟨p3, l3⟩ := big (a := a) (by norm_num : (0 : ℝ) < 1000) hb
    rw [few_lik]
    refine ⟨by positivity, ?_⟩
    rw [log_mul (by positivity) p3.ne', log_mul (by positivity) p2.ne', log_rpow p1, l1, l2, l3]; ring
  have hk0 : 0 < k := by
    refine lt_of_le_of_ne hb.1 fun h0 => ?_
    obtain ⟨_, a, b, hb', hm⟩ := hb
    have h1 := hm 1 zero_le_one a b hb'
    have h2 := (logs (a := a) one_pos hb').1
    have h3 : few.lik K (clock k) a b = 0 := by
      have h4 : dens K a b 0 = 0 := by simp [dens]
      rw [few_lik, ← h0, zero_mul, h4, mul_zero, zero_mul]
    linarith
  refine ⟨k, hk0, ?_, hb, best_turn hk0 hb⟩
  rintro rfl
  obtain ⟨_, a, b, hb', hm⟩ := hb
  obtain ⟨w', x', hx', hall⟩ := h
  have L0 : 0 < log 999 := log_pos (by norm_num)
  have l0 : 0 < log 500 := log_pos (by norm_num)
  -- `log 999 < 9/8 log 500`
  have hLl : log 999 < 9 / 8 * log 500 := by
    have h1 : log ((999 : ℝ) ^ 8) < log ((500 : ℝ) ^ 9) := log_lt_log (by norm_num) (by norm_num)
    rw [log_pow, log_pow] at h1; push_cast at h1; linarith
  have hb2 : 0 < x' / log 999 := div_pos hx' L0
  have h1 := hm (1 / 999) (by norm_num) (x' / log 999 * log (1000 / 999) - w') (x' / log 999) hb2
  obtain ⟨p1, l1⟩ := logs (k := 1 / 999) (a := x' / log 999 * log (1000 / 999) - w') (by norm_num) hb2
  obtain ⟨p2, l2⟩ := logs (k := 1) (a := a) one_pos hb'
  have h2 := log_le_log p1 h1
  rw [l1, l2] at h2
  have e1 : (1 : ℝ) + 1 / 999 = 1000 / 999 := by norm_num
  have e2 : (1 : ℝ) / 999 * 1000 = 1000 / 999 := by norm_num
  have e3 : x' / log 999 * log 1000 - (x' / log 999 * log (1000 / 999) - w') = w' + x' := by
    rw [log_div (by norm_num) (by norm_num)]; field_simp; ring
  have e4 : x' / log 999 * log (1000 / 999) - (x' / log 999 * log (1000 / 999) - w') = w' := by ring
  have e5 : b * log 1000 - a = (b * log 2 - a) + b * log 500 := by
    rw [show (1000 : ℝ) = 2 * 500 by norm_num, log_mul (by norm_num) (by norm_num)]; ring
  rw [e1, e2, e3, e4, show (1 : ℝ) + 1 = 2 by norm_num, one_mul, e5, log_div hx'.ne' L0.ne'] at h2
  have h3 := hall (b * log 2 - a) (b * log 500) (mul_pos hb' l0)
  rw [log_mul hb'.ne' l0.ne'] at h3
  have h4 := log_lt_log L0 hLl
  rw [log_mul (by norm_num) l0.ne'] at h4
  linarith

/-- `log x` is below each of its tangents. -/
lemma log_tangent {c x : ℝ} (hc : 0 < c) (hx : 0 < x) : log x ≤ log c + x / c - 1 := by
  have h := log_le_sub_one_of_pos (div_pos hx hc)
  rw [log_div hx.ne' hc.ne'] at h; linarith

lemma lognormal_two : ∃ w' x', 0 < x' ∧ ∀ w x, 0 < x → 22 * log x + 20 * normal.h w + 2 * normal.h (w + x) + 22 * log (9 / 8) < 22 * log x' + 21 * normal.h w' + normal.h (w' + x') := by
  -- `x'² = 484 / 21`, and the best `x²` is 12.1
  have hs : √(484 / 21 : ℝ) ^ 2 = 484 / 21 := sq_sqrt (by norm_num)
  have hp : 0 < √(484 / 21 : ℝ) := sqrt_pos.2 (by norm_num)
  refine ⟨-√(484 / 21) / 22, √(484 / 21), hp, fun w x hx => ?_⟩
  have h1 := log_tangent (c := 121 / 10) (by norm_num) (pow_pos hx 2)
  have h2 : 22 * log (√(484 / 21 : ℝ)) = 11 * log (484 / 21) := by rw [log_sqrt (by norm_num)]; ring
  rw [log_pow] at h1; push_cast at h1
  have h3 : log (121 / 10) + 2 * log (9 / 8) < log (484 / 21) := by
    rw [show (2 : ℝ) * log (9 / 8) = log ((9 / 8) ^ 2) by rw [log_pow]; norm_num, ← log_mul (by norm_num) (by norm_num)]
    exact log_lt_log (by norm_num) (by norm_num)
  rw [h2]
  simp only [normal]
  have h4 : 0 ≤ (w + x / 11) ^ 2 := sq_nonneg _
  nlinarith

lemma weibull_two : ∃ w' x', 0 < x' ∧ ∀ w x, 0 < x → 22 * log x + 20 * smallest.h w + 2 * smallest.h (w + x) + 22 * log (9 / 8) < 22 * log x' + 21 * smallest.h w' + smallest.h (w' + x') := by
  -- `e^x' = 13`, `e^w' = 22 / 34`
  have h13 : (5 / 2 : ℝ) < log 13 := by
    rw [lt_log_iff_exp_lt (by norm_num)]
    have h1 := exp_one_lt_d9
    have h3 : exp (5 / 2) ^ 2 = exp 1 ^ 5 := by rw [← exp_natCast_mul, ← exp_natCast_mul]; norm_num
    refine lt_of_pow_lt_pow_left₀ 2 (by norm_num) ?_
    rw [h3]
    calc exp 1 ^ 5 < 2.7182818286 ^ 5 := pow_lt_pow_left₀ h1 (exp_pos _).le (by norm_num)
      _ < _ := by norm_num
  refine ⟨log (22 / 34), log 13, by linarith, fun w x hx => ?_⟩
  simp only [smallest]
  rw [exp_add, exp_add, exp_log (by norm_num), exp_log (by norm_num)]
  have hA : 0 < 20 + 2 * exp x := by positivity
  -- over `w`
  have h1 : 22 * w - exp w * (20 + 2 * exp x) ≤ 22 * log 22 - 22 - 22 * log (20 + 2 * exp x) := by
    have := log_tangent (c := 22) (by norm_num) (mul_pos (exp_pos w) hA)
    rw [log_mul (exp_pos _).ne' hA.ne', log_exp] at this; linarith
  -- `20 + 2 e^x ≥ 2 √(40 e^x)`
  have h2 : log 160 + x ≤ 2 * log (20 + 2 * exp x) := by
    have : log (160 * exp x) ≤ log ((20 + 2 * exp x) ^ 2) := log_le_log (by positivity) (by nlinarith [sq_nonneg (20 - 2 * exp x)])
    rw [log_mul (by norm_num) (exp_pos _).ne', log_exp, log_pow] at this; push_cast at this; exact this
  have h3 := log_tangent (c := 22 / 9) (by norm_num) hx
  have h4 : log (5 / 2) ≤ log (log 13) := log_le_log (by norm_num) h13.le
  -- the numbers
  have h5 : 2 * log (22 / 9) - log 160 + 2 * log (9 / 8) + 2 * log 34 - 2 * log (5 / 2) < 2.2 := by
    have e : 2 * log (22 / 9) - log 160 + 2 * log (9 / 8) + 2 * log 34 - 2 * log (5 / 2) = log ((22 / 9) ^ 2 * (9 / 8) ^ 2 * 34 ^ 2 / (160 * (5 / 2) ^ 2)) := by
      conv_rhs => rw [log_div (by norm_num) (by norm_num), log_mul (by norm_num) (by norm_num), log_mul (by norm_num) (by norm_num), log_mul (by norm_num) (by norm_num), log_pow, log_pow, log_pow, log_pow]
      push_cast; ring
    rw [e, log_lt_iff_lt_exp (by norm_num)]
    have h6 := exp_one_gt_d9
    have h7 := add_one_le_exp (0.2 : ℝ)
    have h8 : exp 2.2 = exp 1 * exp 1 * exp 0.2 := by rw [← exp_add, ← exp_add]; norm_num
    rw [h8]
    calc _ < (2.7182818283 : ℝ) * 2.7182818283 * (0.2 + 1) := by norm_num
      _ ≤ _ := by gcongr
  have h6 : log (22 / 34) = log 22 - log 34 := log_div (by norm_num) (by norm_num)
  rw [h6]
  linarith

lemma loglogistic_two : ∃ w' x', 0 < x' ∧ ∀ w x, 0 < x → 22 * log x + 20 * logistic.h w + 2 * logistic.h (w + x) + 22 * log (9 / 8) < 22 * log x' + 21 * logistic.h w' + logistic.h (w' + x') := by
  refine ⟨0, 22, by norm_num, fun w x hx => ?_⟩
  simp only [logistic, exp_zero, zero_add, zero_sub]
  -- the highest density, and its two tails
  have h1 : w - 2 * log (1 + exp w) ≤ -(2 * log 2) := by
    have : log (4 * exp w) ≤ log ((1 + exp w) ^ 2) := log_le_log (by positivity) (by nlinarith [sq_nonneg (1 - exp w)])
    rw [log_mul (by norm_num) (exp_pos _).ne', log_exp, log_pow, show (4 : ℝ) = 2 ^ 2 by norm_num, log_pow] at this; push_cast at this; linarith
  have h2 : 0 ≤ log (1 + exp w) := log_nonneg (by linarith [exp_pos w])
  have h3 : w + x ≤ log (1 + exp (w + x)) := by
    rw [le_log_iff_exp_le (by positivity)]; linarith
  have h4 := log_tangent (c := 11) (by norm_num) hx
  have h5 : log (1 + exp 22) ≤ log 2 + 22 := by
    have : log (1 + exp 22) ≤ log (2 * exp 22) := log_le_log (by positivity) (by linarith [one_le_exp (show (0 : ℝ) ≤ 22 by norm_num)])
    rwa [log_mul (by norm_num) (exp_pos _).ne', log_exp] at this
  have h6 : 22 * log (9 / 8) < 14 * log 2 := by
    have : log ((9 / 8 : ℝ) ^ 22) < log (2 ^ 14) := log_lt_log (by norm_num) (by norm_num)
    rw [log_pow, log_pow] at this; push_cast at this; exact this
  have h7 : log 22 = log 2 + log 11 := by rw [← log_mul (by norm_num) (by norm_num)]; norm_num
  rw [show (1 : ℝ) + 1 = 2 by norm_num, h7]
  linarith

/-- **Theorem 4b** of equivalence_ageing.rst. Take 20 failures at `(1, 1)`, one at `(0, 1000)` and one at `(1000, 0)`. A Weibull, a LogNormal and a LogLogistic each have at least two best answers, at some `k` other than 1 and at `1 / k`. -/
theorem two_clocks_two_best (hK : K = smallest ∨ K = normal ∨ K = logistic) : ∃ k, 0 < k ∧ k ≠ 1 ∧ k ≠ 1 / k ∧ BestAt K few k ∧ BestAt K few (1 / k) := by
  have h : ∃ k, 0 < k ∧ k ≠ 1 ∧ BestAt K few k ∧ BestAt K few (1 / k) := by
    rcases hK with rfl | rfl | rfl
    exacts [two_best weibull_two, two_best lognormal_two, two_best loglogistic_two]
  obtain ⟨k, h0, h1, h2, h3⟩ := h
  refine ⟨k, h0, h1, fun h => h1 ?_, h2, h3⟩
  have : k * k = 1 := by rw [eq_div_iff h0.ne'] at h; exact h
  nlinarith

end Surpyval.EquivalenceTwoBest

#print axioms Surpyval.EquivalenceTwoBest.two_clocks_two_best
