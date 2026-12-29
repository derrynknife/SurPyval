import SurpyvalProofs.RegressionsByMomentsHowFar

/-!
# Newton's steps to the coefficients by moments arrive

Theorem 3 of `docs/proofs/regressions_by_moments.rst`. The step from `theta` is `t • newton theta`, with
`t = 1` halved until `Q` has gone down by at least `t λ² / 4` (`TakesStep`); `path start k` is the place
after `k` steps.
-/

open Real Set Filter Topology Matrix
open Surpyval.RegressionsByMomentsOneAnswer Surpyval.RegressionsByMomentsLength
open Surpyval.RegressionsByMomentsHowFar

namespace Surpyval.RegressionsByMomentsNewton

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-- `Q` goes down by at least `t λ² / 4` on the share `t` of Newton's step. -/
def TakesStep (n x : ι → ℝ) (z : ι → Fin p → ℝ) (theta : Fin (p + 1) → ℝ) (t : ℝ) : Prop :=
  momentCost n x z (theta + t • newton n x z theta) ≤
    momentCost n x z theta - 1 / 4 * t * lam n x z theta ^ 2

open Classical in
/-- How many times the step is halved. (`0` if no number of times would do, which does not happen.) -/
noncomputable def halvings (n x : ι → ℝ) (z : ι → Fin p → ℝ) (theta : Fin (p + 1) → ℝ) : ℕ :=
  if h : ∃ k : ℕ, TakesStep n x z theta ((1 / 2) ^ k) then Nat.find h else 0

/-- The share of Newton's step that is taken: the page's `t`. -/
noncomputable def share (n x : ι → ℝ) (z : ι → Fin p → ℝ) (theta : Fin (p + 1) → ℝ) : ℝ :=
  (1 / 2) ^ halvings n x z theta

/-- The next place. -/
noncomputable def next (n x : ι → ℝ) (z : ι → Fin p → ℝ) (theta : Fin (p + 1) → ℝ) :
    Fin (p + 1) → ℝ := theta + share n x z theta • newton n x z theta

/-- The place after `k` steps. -/
noncomputable def path (n x : ι → ℝ) (z : ι → Fin p → ℝ) (start : Fin (p + 1) → ℝ) (k : ℕ) :
    Fin (p + 1) → ℝ := (next n x z)^[k] start

section
variable {n x : ι → ℝ} {z : ι → Fin p → ℝ}

/-- No row moves by more than `s` on the whole step. -/
lemma abs_eta_newton (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    (theta : Fin (p + 1) → ℝ) (i : ι) : |eta z (newton n x z theta) i| ≤ off n x z theta := by
  have h := abs_eta_le hn hx hR theta (newton n x z theta) i
  rwa [(newton_facts hn hx hR theta).1, sqrt_sq (lam_nonneg theta)] at h

/-! ## (a) -/

/-- **Theorem 3 (a)** of regressions_by_moments.rst: a share `t ≤ min(1, 1/s)` of the step is always
taken. -/
theorem moments_step_taken (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    (theta : Fin (p + 1) → ℝ) {t : ℝ} (ht : 0 < t) (h1 : t ≤ 1) (hs : t * off n x z theta ≤ 1) :
    TakesStep n x z theta t := by
  have hd := newton_facts hn hx hR theta
  have hcost := momentCost_add n x z theta (t • newton n x z theta)
  have hslope : (∑ i, (n i * (ratio x z theta i - 1)) • withOne (z i)) =
      -costSlope n x z theta := by rw [costSlope, neg_neg]
  rw [hslope, dotProduct_smul, neg_dotProduct, hd.2, neg_neg, smul_eq_mul] at hcost
  simp only [eta_smul] at hcost
  have hgap : ∑ i, n i * ratio x z theta i * expGap (t * eta z (newton n x z theta) i) ≤
      3 / 4 * t * lam n x z theta ^ 2 := by
    have h2 : ∀ i, n i * ratio x z theta i * expGap (t * eta z (newton n x z theta) i) ≤
        3 / 4 * t * (n i * ratio x z theta i * eta z (newton n x z theta) i ^ 2) := by
      intro i
      have h3 : |t * eta z (newton n x z theta) i| ≤ 1 := by
        rw [abs_mul, abs_of_pos ht]
        exact (mul_le_mul_of_nonneg_left (abs_eta_newton hn hx hR theta i) ht.le).trans hs
      have h4 := expGap_le h3
      have h5 : exp 1 - 1 - 1 ≤ 3 / 4 := by linarith [exp_one_lt_d9]
      have h6 : expGap (t * eta z (newton n x z theta) i) ≤
          3 / 4 * (t * eta z (newton n x z theta) i ^ 2) := by
        have h7 : 0 ≤ (t * eta z (newton n x z theta) i) ^ 2 := by positivity
        have h8 : (t * eta z (newton n x z theta) i) ^ 2 ≤ t * eta z (newton n x z theta) i ^ 2 := by
          have : 0 ≤ t * eta z (newton n x z theta) i ^ 2 := by positivity
          nlinarith
        nlinarith
      have h9 := mul_pos (hn i) (ratio_pos hx z theta i)
      nlinarith [mul_le_mul_of_nonneg_left h6 h9.le]
    refine (Finset.sum_le_sum fun i _ => h2 i).trans ?_
    rw [← Finset.mul_sum, ← stepSq_bend, hd.1]
  rw [TakesStep, hcost]
  linarith

lemma exists_halving (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    (theta : Fin (p + 1) → ℝ) : ∃ k : ℕ, TakesStep n x z theta ((1 / 2) ^ k) := by
  have hs := off_nonneg (n := n) (x := x) (z := z) theta
  obtain ⟨k, hk⟩ := exists_pow_lt_of_lt_one (show (0 : ℝ) < 1 / (off n x z theta + 1) by positivity)
    (show (1 / 2 : ℝ) < 1 by norm_num)
  refine ⟨k, moments_step_taken hn hx hR theta (by positivity)
    (pow_le_one₀ (by norm_num) (by norm_num)) ?_⟩
  rw [lt_div_iff₀ (by positivity)] at hk
  have : (0 : ℝ) < (1 / 2) ^ k := by positivity
  nlinarith

lemma share_pos (theta : Fin (p + 1) → ℝ) : 0 < share n x z theta := by unfold share; positivity

/-- The share that is taken is one that takes `Q` down. -/
lemma share_takes (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    (theta : Fin (p + 1) → ℝ) : TakesStep n x z theta (share n x z theta) := by
  classical
  have h := exists_halving hn hx hR theta
  rw [share, halvings, dite_eq_left h]
  exact Nat.find_spec h

/-- **Theorem 3 (a)** of regressions_by_moments.rst: `t` is never below `min(1, 1/(2s))`. (Where `s` is
`0` all of the step is taken.) -/
theorem moments_share_ge (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    (theta : Fin (p + 1) → ℝ) :
    share n x z theta = 1 ∨ 1 / (2 * off n x z theta) ≤ share n x z theta := by
  classical
  have h := exists_halving hn hx hR theta
  have hs := off_nonneg (n := n) (x := x) (z := z) theta
  rcases Nat.eq_zero_or_pos (halvings n x z theta) with h0 | h0
  · left; rw [share, h0, pow_zero]
  · right
    obtain ⟨k, hk⟩ := Nat.exists_eq_succ_of_ne_zero h0.ne'
    have hnot : ¬ TakesStep n x z theta ((1 / 2) ^ k) := by
      have hk' : k < Nat.find h := by
        have : halvings n x z theta = Nat.find h := by rw [halvings, dite_eq_left h]
        omega
      exact Nat.find_min h hk'
    have h1 : 1 < (1 / 2 : ℝ) ^ k * off n x z theta := by
      by_contra hcon; push Not at hcon
      exact hnot (moments_step_taken hn hx hR theta (by positivity)
        (pow_le_one₀ (by norm_num) (by norm_num)) hcon)
    have h2 : 0 < off n x z theta := by
      rcases hs.eq_or_lt with h3 | h3
      · rw [← h3, mul_zero] at h1; linarith
      · exact h3
    rw [share, hk, div_le_iff₀ (by positivity), pow_succ]
    nlinarith

/-- **Theorem 3 (b)** of regressions_by_moments.rst: once `s` is at most `1/4` (or only at most `1`) the
steps are whole. -/
theorem moments_step_whole (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    {theta : Fin (p + 1) → ℝ} (hs : off n x z theta ≤ 1) :
    next n x z theta = theta + newton n x z theta := by
  classical
  have h1 : TakesStep n x z theta ((1 / 2) ^ 0) :=
    moments_step_taken hn hx hR theta (by norm_num) (by norm_num) (by simpa using hs)
  have h : ∃ k : ℕ, TakesStep n x z theta ((1 / 2) ^ k) := ⟨0, h1⟩
  have h2 : halvings n x z theta = 0 := by
    rw [halvings, dite_eq_left h]; exact (Nat.find_eq_zero h).mpr h1
  rw [next, share, h2, pow_zero, one_smul]

/-! ## (b) -/

/-- **Theorem 3 (b)** of regressions_by_moments.rst: after a whole step `s` is at most
`e^s (e^s - 1 - s)`, whatever it was. -/
theorem moments_off_next (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    (theta : Fin (p + 1) → ℝ) :
    off n x z (theta + newton n x z theta) ≤
      exp (off n x z theta) * (exp (off n x z theta) - 1 - off n x z theta) := by
  set s := off n x z theta with hsdef
  set d := newton n x z theta with hddef
  have hs : 0 ≤ s := off_nonneg theta
  have hd := newton_facts hn hx hR theta
  have hA := bend_posDef hn hx hR theta
  have hA' := bend_posDef hn hx hR (theta + d)
  have hE : 0 ≤ exp s - 1 - s := by linarith [add_one_le_exp s]
  have hrow : ∀ i, |eta z d i| ≤ s := abs_eta_newton hn hx hR theta
  -- the new curvature is at least `e^(-s)` times the old
  have hbend : ∀ v, stepSq (bend n x z theta) v ≤ exp s * stepSq (bend n x z (theta + d)) v := by
    intro v
    rw [stepSq_bend, stepSq_bend, Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [ratio_add]
    have h1 : 1 ≤ exp s * exp (-eta z d i) := by
      rw [← exp_add]; exact one_le_exp (by linarith [(abs_le.mp (hrow i)).2])
    have h2 : 0 ≤ n i * ratio x z theta i * eta z v i ^ 2 := by
      have := hn i; have := ratio_pos hx z theta i; positivity
    calc n i * ratio x z theta i * eta z v i ^ 2
        ≤ n i * ratio x z theta i * eta z v i ^ 2 * (exp s * exp (-eta z d i)) :=
          le_mul_of_one_le_right h2 h1
      _ = _ := by ring
  -- the new widths
  have hwide : wide n x z (theta + d) ≤ exp (s / 2) * wide n x z theta := by
    have h0 : 0 ≤ exp (s / 2) * wide n x z theta := mul_nonneg (exp_pos _).le (wide_nonneg theta)
    refine Real.iSup_le (fun i => ?_) h0
    rw [sqrt_le_left h0]
    refine slopeSq_le hA' (by positivity) fun v => ?_
    have h1 := (sq_le hA (withOne (z i)) v).trans (mul_le_mul_of_nonneg_right
      (slopeSq_le_wide hn hx hR theta i) (stepSq_nonneg hA v))
    have h2 := mul_le_mul_of_nonneg_left (hbend v) (sq_nonneg (wide n x z theta))
    have h3 : (exp (s / 2) * wide n x z theta) ^ 2 = exp s * wide n x z theta ^ 2 := by
      rw [mul_pow, ← exp_natCast_mul]; congr 2; push_cast; ring
    rw [h3]; linarith
  -- the new slope
  have hg : ∀ v, costSlope n x z (theta + d) ⬝ᵥ v =
      -∑ i, n i * ratio x z theta i * expGap (eta z d i) * eta z v i := by
    intro v
    have h1 : costSlope n x z theta ⬝ᵥ v = -∑ i, n i * ratio x z theta i * eta z d i * eta z v i := by
      have h2 : bend n x z theta *ᵥ d = -costSlope n x z theta := by
        rw [hddef, newton, mulVec_neg, mulVec_inv hA]
      have h3 : costSlope n x z theta ⬝ᵥ v = -(v ⬝ᵥ bend n x z theta *ᵥ d) := by
        rw [h2, dotProduct_neg, neg_neg, dotProduct_comm]
      rw [h3, bend, sum_mulVec, dotProduct_sum]
      congr 1
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [smul_mulVec, dotProduct_smul, vecMulVec_mulVec, dotProduct_smul]
      simp only [eta, smul_eq_mul, op_smul_eq_smul, dotProduct_comm v]
      ring
    rw [costSlope_add, h1, neg_add_eq_sub, ← Finset.sum_sub_distrib, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    unfold expGap; ring
  rcases hs.eq_or_lt with h0 | hspos
  · -- at the solution itself
    have hz : ∀ i, eta z d i = 0 := fun i => by
      have := hrow i; rw [← h0] at this; exact abs_nonpos_iff.mp this
    have h1 : costSlope n x z (theta + d) = 0 := by
      refine dotProduct_self_eq_zero.mp ?_
      rw [hg]; simp [hz, expGap]
    have h2 : lam n x z (theta + d) = 0 := by rw [lam, h1, zero_dotProduct, sqrt_zero]
    rw [off, h2, mul_zero]
    exact mul_nonneg (exp_pos _).le hE
  have hlam : lam n x z (theta + d) ≤ exp (s / 2) * ((exp s - 1 - s) / s * lam n x z theta) := by
    have h0 : 0 ≤ exp (s / 2) * ((exp s - 1 - s) / s * lam n x z theta) := by
      have := lam_nonneg (n := n) (x := x) (z := z) theta; positivity
    rw [lam, sqrt_le_left h0]
    refine slopeSq_le hA' (by positivity) fun v => ?_
    have hw : ∀ i, 0 ≤ n i * ratio x z theta i := fun i =>
      (mul_pos (hn i) (ratio_pos hx z theta i)).le
    -- Schwarz's inequality for the sum over the rows
    have h1 : (∑ i, n i * ratio x z theta i * expGap (eta z d i) * eta z v i) ^ 2 ≤
        (∑ i, n i * ratio x z theta i * expGap (eta z d i) ^ 2) *
          ∑ i, n i * ratio x z theta i * eta z v i ^ 2 := by
      refine Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul _ (fun i _ => ?_) (fun i _ => ?_)
        fun i _ => ?_
      · have := hw i; positivity
      · have := hw i; positivity
      · exact le_of_eq (by ring)
    have h2 : ∑ i, n i * ratio x z theta i * expGap (eta z d i) ^ 2 ≤
        ((exp s - 1 - s) / s * lam n x z theta) ^ 2 := by
      rw [mul_pow, ← hd.1, stepSq_bend, Finset.mul_sum]
      refine Finset.sum_le_sum fun i _ => ?_
      have h3 : expGap (eta z d i) ≤ (exp s - 1 - s) / s * |eta z d i| := by
        have h4 := expGap_le (hrow i)
        have h5 : eta z d i ^ 2 ≤ s * |eta z d i| := by
          rw [← sq_abs, sq]; exact mul_le_mul_of_nonneg_right (hrow i) (abs_nonneg _)
        have h6 : expGap (eta z d i) * s ^ 2 ≤ (exp s - 1 - s) * |eta z d i| * s := by
          calc _ ≤ _ := h4
            _ ≤ (exp s - 1 - s) * (s * |eta z d i|) := by gcongr
            _ = _ := by ring
        rw [div_mul_eq_mul_div, le_div_iff₀ hspos]
        have h7 : expGap (eta z d i) * s * s ≤ (exp s - 1 - s) * |eta z d i| * s := by
          calc _ = expGap (eta z d i) * s ^ 2 := by ring
            _ ≤ _ := h6
        exact le_of_mul_le_mul_right h7 hspos
      have h8 : expGap (eta z d i) ^ 2 ≤ ((exp s - 1 - s) / s) ^ 2 * eta z d i ^ 2 := by
        calc _ ≤ ((exp s - 1 - s) / s * |eta z d i|) ^ 2 := by
              have := expGap_nonneg (eta z d i); gcongr
          _ = _ := by rw [mul_pow, sq_abs]
      calc _ ≤ n i * ratio x z theta i * (((exp s - 1 - s) / s) ^ 2 * eta z d i ^ 2) :=
            mul_le_mul_of_nonneg_left h8 (hw i)
        _ = _ := by ring
    rw [hg, neg_sq]
    refine h1.trans ?_
    rw [← stepSq_bend]
    have h3 : (exp (s / 2) * ((exp s - 1 - s) / s * lam n x z theta)) ^ 2 =
        ((exp s - 1 - s) / s * lam n x z theta) ^ 2 * exp s := by
      rw [mul_pow, ← exp_natCast_mul, mul_comm]; congr 2; push_cast; ring
    rw [h3, mul_assoc]
    exact mul_le_mul h2 (hbend v) (stepSq_nonneg hA v) (sq_nonneg _)
  calc off n x z (theta + d) ≤ exp (s / 2) * wide n x z theta *
        (exp (s / 2) * ((exp s - 1 - s) / s * lam n x z theta)) :=
        mul_le_mul hwide hlam (lam_nonneg _) (mul_nonneg (exp_pos _).le (wide_nonneg theta))
    _ = (exp (s / 2) * exp (s / 2)) * ((exp s - 1 - s) / s * (wide n x z theta * lam n x z theta)) := by
        ring
    _ = exp s * (exp s - 1 - s) := by
        rw [← exp_add, add_halves]
        change _ * (_ * s) = _
        rw [div_mul_cancel₀ _ hspos.ne']

end

end Surpyval.RegressionsByMomentsNewton

#print axioms Surpyval.RegressionsByMomentsNewton.moments_step_taken
#print axioms Surpyval.RegressionsByMomentsNewton.moments_share_ge
#print axioms Surpyval.RegressionsByMomentsNewton.moments_step_whole
#print axioms Surpyval.RegressionsByMomentsNewton.moments_off_next
