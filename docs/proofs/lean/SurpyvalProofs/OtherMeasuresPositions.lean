import Mathlib

/-!
# Bounds on the plotting positions

`docs/proofs/other_measures.rst`, Lemma D. `R` failures at different ages among `n` units, with `Y j` on test just before the failure `j`, itself included, for `j = 0, ..., R - 1`: here the failures are counted from 0, so that the page's `j / n` and
`(R - j + 1) / R` are `(j + 1) / n` and `(R - j) / R`. There is a `κ`, above 0 and at most 1, that depends on the rule alone, with `κ (j + 1) / n ≤ p j ≤ 1 - κ (R - j) / R`.
-/

open Real Finset

namespace Surpyval.OtherMeasuresPositions

/-- The numbers on test at the failures: at most `n`, at least 1, and one fewer or less at each failure than at the one before, which has left. -/
structure OnTest (n R : ℕ) (Y : ℕ → ℕ) : Prop where
  most : ∀ i < R, Y i ≤ n
  least : ∀ i < R, 1 ≤ Y i
  falls : ∀ i, i + 1 < R → Y (i + 1) + 1 ≤ Y i

variable {n R : ℕ} {Y : ℕ → ℕ}

/-- The later failures are still on test. -/
lemma OnTest.later (h : OnTest n R Y) {j : ℕ} (hj : j < R) : R - j ≤ Y j := by
  have : ∀ d j, R - j = d + 1 → j < R → R - j ≤ Y j := fun d => by
    induction d with
    | zero => intro j e hj; have := h.least j hj; omega
    | succ d ih =>
      intro j e hj
      have := ih (j + 1) (by omega) (by omega)
      have := h.falls j (by omega)
      omega
  exact this (R - j - 1) j (by omega) hj

/-- The Nelson-Aalen sum up to the failure `j`. -/
noncomputable def sumTo (Y : ℕ → ℕ) (j : ℕ) : ℝ := ∑ i ∈ range (j + 1), 1 / (Y i : ℝ)

/-- **The positions**: Nelson-Aalen's. -/
noncomputable def nelsonAt (Y : ℕ → ℕ) (j : ℕ) : ℝ := 1 - exp (-sumTo Y j)
/-- Kaplan-Meier's. -/
noncomputable def kaplanAt (Y : ℕ → ℕ) (j : ℕ) : ℝ := 1 - ∏ i ∈ range (j + 1), (1 - 1 / (Y i : ℝ))
/-- The mean order number after `j` failures. It starts at 0, and goes up at each failure by `(n + 1 - ρ) / (Y + 1)`. -/
noncomputable def orderNumber (n : ℕ) (Y : ℕ → ℕ) : ℕ → ℝ
  | 0 => 0
  | j + 1 => orderNumber n Y j + (n + 1 - orderNumber n Y j) / (Y j + 1)
/-- The positions from it, `(ρ - A) / (n + B)`: Blom's, Benard's, Hazen's and their like. -/
noncomputable def orderAt (A B : ℝ) (n : ℕ) (Y : ℕ → ℕ) (j : ℕ) : ℝ := (orderNumber n Y (j + 1) - A) / (n + B)

lemma order_closed (n : ℕ) (Y : ℕ → ℕ) (j : ℕ) : n + 1 - orderNumber n Y j = (n + 1) * ∏ i ∈ range j, ((Y i : ℝ) / (Y i + 1)) := by
  induction j with
  | zero => simp [orderNumber]
  | succ j ih =>
    rw [prod_range_succ, ← mul_assoc, ← ih, orderNumber]
    have : (Y j : ℝ) + 1 ≠ 0 := by positivity
    field_simp; ring

lemma sum_low (h : OnTest n R Y) {j : ℕ} (hj : j < R) : ((j : ℝ) + 1) / n ≤ sumTo Y j := by
  have : ∑ _i ∈ range (j + 1), 1 / (n : ℝ) ≤ sumTo Y j := sum_le_sum fun i hi => by
    have hi' : i < R := (mem_range.1 hi).trans_le hj
    exact one_div_le_one_div_of_le (by exact_mod_cast h.least i hi') (by exact_mod_cast h.most i hi')
  rw [sum_const, card_range, nsmul_eq_mul, mul_one_div] at this
  exact_mod_cast this

lemma sum_high (h : OnTest n R Y) {j : ℕ} (hj : j < R) : exp (-1) * (((R : ℝ) - j) / R) ≤ exp (-sumTo Y j) := by
  have R0 : (0:ℝ) < R := by exact_mod_cast (Nat.zero_le j).trans_lt hj
  have b : ∀ j < R, ∑ i ∈ range j, 1 / (Y i : ℝ) ≤ log R - log (R - j) := fun j => by
    induction j with
    | zero => intro _; simp
    | succ j ih =>
      intro hj
      have m : ((j : ℝ) + 1) < R := by exact_mod_cast hj
      have y : (R : ℝ) - j ≤ Y j := by
        have := h.later (show j < R by omega)
        have e : ((R - j : ℕ) : ℝ) = R - j := Nat.cast_sub (by omega)
        rw [← e]; exact_mod_cast this
      have d1 : 0 < (R : ℝ) - j := by linarith
      have d2 : 0 < (R : ℝ) - (j + 1) := by linarith
      have s : 1 / (Y j : ℝ) ≤ log (R - j) - log (R - (j + 1)) := by
        refine (one_div_le_one_div_of_le d1 y).trans ?_
        have := log_le_sub_one_of_pos (div_pos d2 d1)
        rw [log_div d2.ne' d1.ne'] at this
        have e : ((R : ℝ) - (j + 1)) / (R - j) - 1 = -(1 / (R - j)) := by field_simp; ring
        rw [e] at this; linarith
      rw [sum_range_succ]; push_cast
      linarith [ih (by omega)]
  have last : 1 / (Y j : ℝ) ≤ 1 := by
    rw [div_le_one (by exact_mod_cast h.least j hj)]; exact_mod_cast h.least j hj
  have d : 0 < (R : ℝ) - j := sub_pos.2 (by exact_mod_cast hj)
  have e : exp (-1) * (((R : ℝ) - j) / R) = exp (-1 + (log (R - j) - log R)) := by
    rw [exp_add, exp_sub, exp_log d, exp_log R0]
  rw [e]
  refine exp_le_exp.2 ?_
  unfold sumTo; rw [sum_range_succ]
  linarith [b j hj]

lemma share_le_one (h : OnTest n R Y) {j : ℕ} (hj : j < R) : ((j : ℝ) + 1) / n ≤ 1 := by
  have a := h.later (show 0 < R by omega)
  have b := h.most 0 (by omega)
  have n0 : (0:ℝ) < n := by exact_mod_cast (show 0 < n by omega)
  rw [div_le_one n0]; exact_mod_cast (show j + 1 ≤ n by omega)

/-- `1 - e ^ (-x) ≥ (1 - e ^ (-1)) x` from 0 to 1. -/
lemma chord {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1) : (1 - exp (-1)) * x ≤ 1 - exp (-x) := by
  have c := convexOn_exp.2 (Set.mem_univ (0:ℝ)) (Set.mem_univ (-1:ℝ)) (show 0 ≤ 1 - x by linarith) h0 (by ring)
  simp only [smul_eq_mul, mul_zero, zero_add, exp_zero, mul_one, mul_neg] at c
  linarith

lemma e_half : exp (-1) < 1 / 2 := by
  have := add_one_lt_exp (show (1:ℝ) ≠ 0 by norm_num)
  rw [exp_neg, inv_lt_comm₀ (exp_pos 1) (by norm_num)]; norm_num at this ⊢; exact this

lemma low_of_sum (h : OnTest n R Y) {j : ℕ} (hj : j < R) : (1 - exp (-1)) * (((j : ℝ) + 1) / n) ≤ 1 - exp (-sumTo Y j) := by
  refine (chord (by positivity) (share_le_one h hj)).trans ?_
  have := exp_le_exp.2 (neg_le_neg (sum_low h hj)); linarith

/-- **Lemma D** of other_measures.rst for Nelson-Aalen, with `κ = 1 / e`. -/
theorem positions_nelson (h : OnTest n R Y) {j : ℕ} (hj : j < R) : exp (-1) * (((j : ℝ) + 1) / n) ≤ nelsonAt Y j ∧ nelsonAt Y j ≤ 1 - exp (-1) * (((R : ℝ) - j) / R) := by
  constructor
  · refine (mul_le_mul_of_nonneg_right ?_ (by positivity)).trans (low_of_sum h hj)
    linarith [e_half]
  · unfold nelsonAt; linarith [sum_high h hj]

lemma one_sub_pos (h : OnTest n R Y) {i : ℕ} (hi : i < R) : 0 ≤ 1 - 1 / (Y i : ℝ) := by
  have : (1:ℝ) ≤ Y i := by exact_mod_cast h.least i hi
  rw [sub_nonneg, div_le_one (by linarith)]; exact this

lemma kaplan_first (h : OnTest n R Y) : ∀ j < R, ((R : ℝ) - j) / R ≤ ∏ i ∈ range j, (1 - 1 / (Y i : ℝ)) := fun j => by
  induction j with
  | zero => intro hj; simp [show (R:ℝ) ≠ 0 by exact_mod_cast hj.ne']
  | succ j ih =>
    intro hj
    have R0 : (0:ℝ) < R := by exact_mod_cast (Nat.zero_le _).trans_lt hj
    have m : ((j : ℝ) + 1) < R := by exact_mod_cast hj
    have d1 : 0 < (R : ℝ) - j := by linarith
    have y : (R : ℝ) - j ≤ Y j := by
      have := h.later (show j < R by omega)
      have e : ((R - j : ℕ) : ℝ) = R - j := Nat.cast_sub (by omega)
      rw [← e]; exact_mod_cast this
    have s := one_div_le_one_div_of_le d1 y
    rw [prod_range_succ]
    calc ((R : ℝ) - (j + 1 : ℕ)) / R = (R - j) / R * (1 - 1 / (R - j)) := by push_cast; field_simp; ring
      _ ≤ _ := mul_le_mul (ih (by omega)) (by linarith) (by rw [sub_nonneg, div_le_one d1]; linarith) (prod_nonneg fun i hi => one_sub_pos h (by have := mem_range.1 hi; omega))

/-- **Lemma D** of other_measures.rst for Kaplan-Meier, with `κ = 1 / 2`. A last failure with no other unit on test is plotted at 1, and is left out. -/
theorem positions_kaplan (h : OnTest n R Y) {j : ℕ} (hj : j < R) : 1 / 2 * (((j : ℝ) + 1) / n) ≤ kaplanAt Y j ∧ (Y j ≠ 1 → kaplanAt Y j ≤ 1 - 1 / 2 * (((R : ℝ) - j) / R)) := by
  constructor
  · have a : ∏ i ∈ range (j + 1), (1 - 1 / (Y i : ℝ)) ≤ exp (-sumTo Y j) := by
      unfold sumTo; rw [← sum_neg_distrib, exp_sum]
      exact prod_le_prod₀ (fun i hi => one_sub_pos h (by have := mem_range.1 hi; omega)) fun i _ => by linarith [add_one_le_exp (-(1 / (Y i : ℝ)))]
    refine (mul_le_mul_of_nonneg_right ?_ (by positivity)).trans ((low_of_sum h hj).trans ?_)
    · linarith [e_half]
    · unfold kaplanAt; linarith
  · intro one
    have two : (2:ℝ) ≤ Y j := by have := h.least j hj; exact_mod_cast (show 2 ≤ Y j by omega)
    have half : 1 / 2 ≤ 1 - 1 / (Y j : ℝ) := by
      have := one_div_le_one_div_of_le two_pos two; linarith
    have f := kaplan_first h j hj
    unfold kaplanAt; rw [prod_range_succ]
    have := mul_le_mul f half (by norm_num) (prod_nonneg fun i hi => one_sub_pos h (by have := mem_range.1 hi; omega))
    linarith

lemma order_facts (h : OnTest n R Y) : ∀ j < R, (Y j : ℝ) + 1 ≤ n + 1 - orderNumber n Y j ∧ (j : ℝ) + 1 ≤ orderNumber n Y (j + 1) := fun j => by
  have step : ∀ j, (Y j : ℝ) + 1 ≤ n + 1 - orderNumber n Y j → orderNumber n Y j + 1 ≤ orderNumber n Y (j + 1) := fun j k => by
    have : 1 ≤ (n + 1 - orderNumber n Y j) / ((Y j : ℝ) + 1) := by rwa [one_le_div (by positivity)]
    rw [orderNumber]; linarith
  induction j with
  | zero =>
    intro hj
    have a : (Y 0 : ℝ) + 1 ≤ n + 1 - orderNumber n Y 0 := by
      have : (Y 0 : ℝ) ≤ n := by exact_mod_cast h.most 0 hj
      simp only [orderNumber]; linarith
    refine ⟨a, ?_⟩
    have := step 0 a; simp only [orderNumber, CharP.cast_eq_zero] at this ⊢; linarith
  | succ j ih =>
    intro hj
    obtain ⟨a, b⟩ := ih (by omega)
    have f : (Y (j + 1) : ℝ) + 1 ≤ Y j := by exact_mod_cast h.falls j hj
    have c : (Y j : ℝ) ≤ n + 1 - orderNumber n Y (j + 1) := by
      have y0 : (0:ℝ) < Y j + 1 := by positivity
      have e : n + 1 - orderNumber n Y (j + 1) = (n + 1 - orderNumber n Y j) * (Y j / (Y j + 1)) := by rw [orderNumber]; field_simp; ring
      rw [e]
      calc (Y j : ℝ) = (Y j + 1) * (Y j / (Y j + 1)) := by field_simp
        _ ≤ _ := mul_le_mul_of_nonneg_right a (by positivity)
    have a' := f.trans c
    refine ⟨a', ?_⟩
    have := step (j + 1) a'
    push_cast; linarith

/-- The `κ` of the mean order numbers. -/
noncomputable def orderKappa (A B : ℝ) : ℝ := min (1 - max A 0) (min 1 (A + B) * exp (-1)) / (1 + max B 0)

lemma orderKappa_range {A B : ℝ} (hA : A < 1) (hAB : 0 < A + B) : 0 < orderKappa A B ∧ orderKappa A B ≤ 1 := by
  have b := le_max_right B 0
  unfold orderKappa
  refine ⟨div_pos (lt_min (by linarith [max_lt hA one_pos]) (mul_pos (lt_min one_pos hAB) (exp_pos _))) (by linarith), ?_⟩
  rw [div_le_one (by linarith)]
  linarith [min_le_left (1 - max A 0) (min 1 (A + B) * exp (-1)), le_max_right A 0]

/-- **Lemma D** of other_measures.rst for the positions `(ρ - A) / (n + B)` of the mean order numbers `ρ`, with `A < 1` and `A + B > 0`. -/
theorem positions_order {A B : ℝ} (hA : A < 1) (hAB : 0 < A + B) (h : OnTest n R Y) {j : ℕ} (hj : j < R) :
    orderKappa A B * (((j : ℝ) + 1) / n) ≤ orderAt A B n Y j ∧ orderAt A B n Y j ≤ 1 - orderKappa A B * (((R : ℝ) - j) / R) := by
  have n1 : (1:ℝ) ≤ n := by
    have := h.later hj; have := h.most j hj; exact_mod_cast (show 1 ≤ n by omega)
  have nB : 0 < (n:ℝ) + B := by linarith
  have c0 : 0 < 1 + max B 0 := by linarith [le_max_right B 0]
  have most : (n:ℝ) + B ≤ n * (1 + max B 0) := by nlinarith [le_max_left B 0, le_max_right B 0]
  obtain ⟨f1, f2⟩ := order_facts h j hj
  constructor
  · have k : orderKappa A B ≤ (1 - max A 0) / (1 + max B 0) := div_le_div_of_nonneg_right (min_le_left _ _) c0.le
    have a0 : 0 ≤ 1 - max A 0 := by linarith [max_lt hA one_pos]
    have j0 : (0:ℝ) ≤ j := j.cast_nonneg
    have num : (1 - max A 0) * (j + 1) ≤ orderNumber n Y (j + 1) - A := by nlinarith [le_max_left A 0, le_max_right A 0]
    calc orderKappa A B * (((j : ℝ) + 1) / n) ≤ (1 - max A 0) / (1 + max B 0) * (((j : ℝ) + 1) / n) := mul_le_mul_of_nonneg_right k (by positivity)
      _ = (1 - max A 0) * (j + 1) / (n * (1 + max B 0)) := by rw [div_mul_div_comm, mul_comm (1 + max B 0)]
      _ ≤ (1 - max A 0) * (j + 1) / (n + B) := div_le_div_of_nonneg_left (by positivity) nB most
      _ ≤ _ := div_le_div_of_nonneg_right num nB.le
  · have k : orderKappa A B ≤ min 1 (A + B) * exp (-1) / (1 + max B 0) := div_le_div_of_nonneg_right (min_le_right _ _) c0.le
    have m0 : 0 < min 1 (A + B) := lt_min one_pos hAB
    set q := n + 1 - orderNumber n Y (j + 1) with hq
    -- at least one is left
    have q1 : 1 ≤ q := by
      have y1 : (1:ℝ) ≤ Y j := by exact_mod_cast h.least j hj
      have e : q = (n + 1 - orderNumber n Y j) * (Y j / (Y j + 1)) := by rw [hq, orderNumber]; field_simp; ring
      rw [e]
      calc (1:ℝ) ≤ Y j := y1
        _ = (Y j + 1) * (Y j / (Y j + 1)) := by field_simp
        _ ≤ _ := mul_le_mul_of_nonneg_right f1 (by positivity)
    have q2 : (n + 1) * (exp (-1) * (((R : ℝ) - j) / R)) ≤ q := by
      rw [hq, order_closed]
      refine mul_le_mul_of_nonneg_left ((sum_high h hj).trans ?_) (by positivity)
      unfold sumTo; rw [← sum_neg_distrib, exp_sum]
      refine prod_le_prod₀ (fun i _ => (exp_pos _).le) fun i hi => ?_
      have y0 : (0:ℝ) < Y i := by exact_mod_cast h.least i (by have := mem_range.1 hi; omega)
      rw [exp_neg, inv_le_comm₀ (exp_pos _) (by positivity), inv_div]
      have := add_one_le_exp (1 / (Y i : ℝ))
      calc ((Y i : ℝ) + 1) / Y i = 1 / Y i + 1 := by field_simp; ring
        _ ≤ _ := this
    have e : 1 - orderAt A B n Y j = (q + (A + B) - 1) / (n + B) := by unfold orderAt; rw [hq]; field_simp; ring
    have num : min 1 (A + B) * q ≤ q + (A + B) - 1 := by
      rcases le_total 1 (A + B) with c | c
      · rw [min_eq_left c]; linarith
      · rw [min_eq_right c]; nlinarith
    have r0 : 0 ≤ ((R : ℝ) - j) / R := div_nonneg (sub_nonneg.2 (by exact_mod_cast hj.le)) (by positivity)
    have t : orderKappa A B * (((R : ℝ) - j) / R) ≤ 1 - orderAt A B n Y j := by
      rw [e]
      calc orderKappa A B * (((R : ℝ) - j) / R) ≤ min 1 (A + B) * exp (-1) / (1 + max B 0) * (((R : ℝ) - j) / R) := mul_le_mul_of_nonneg_right k r0
        _ = min 1 (A + B) * (exp (-1) * (((R : ℝ) - j) / R)) * 1 / (1 + max B 0) := by ring
        _ ≤ min 1 (A + B) * (exp (-1) * (((R : ℝ) - j) / R)) * ((n + 1) / (n + B)) := by
          rw [mul_div_assoc]
          refine mul_le_mul_of_nonneg_left ?_ (by have := exp_pos (-1:ℝ); positivity)
          rw [div_le_div_iff₀ c0 nB]; nlinarith [le_max_left B 0, le_max_right B 0]
        _ = min 1 (A + B) * ((n + 1) * (exp (-1) * (((R : ℝ) - j) / R))) / (n + B) := by ring
        _ ≤ min 1 (A + B) * q / (n + B) := div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left q2 m0.le) nB.le
        _ ≤ _ := div_le_div_of_nonneg_right num nB.le
    linarith

end Surpyval.OtherMeasuresPositions

#print axioms Surpyval.OtherMeasuresPositions.positions_nelson
#print axioms Surpyval.OtherMeasuresPositions.positions_kaplan
#print axioms Surpyval.OtherMeasuresPositions.positions_order
#print axioms Surpyval.OtherMeasuresPositions.orderKappa_range
