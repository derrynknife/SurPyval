import Mathlib

/-!
# Taylor sums of a function whose slope is a multiple of itself

For Theorem 17 of `docs/proofs/gamma_beta_gompertz.rst`: a function `A` with `A' = A h`, and bounds on `h` and on its slopes, has all its derivatives bounded by a recursion; and what a Taylor sum over many points leaves out is bounded by the next derivative.
-/

open Real Set Filter Topology Finset
open scoped Nat ContDiff

namespace Surpyval.GeneralTaylor

/-- The page's `T_j`: `T_0 = start`, and `T_{j+1} = Σ_{i ≤ j} binom(j, i) T_i ([i = j] β + [i < j] (Z + T_{j-i}))`. -/
noncomputable def orders (β Z start : ℝ) : ℕ → ℝ
  | 0 => start
  | j + 1 => ∑ i : Fin (j + 1), (j.choose i : ℝ) * orders β Z start i * (if (i : ℕ) = j then β else Z + orders β Z start (j - i))
decreasing_by all_goals omega

variable {A h f : ℝ → ℝ} {β Z start D : ℝ}

lemma orders_succ (j : ℕ) : orders β Z start (j + 1) = ∑ i ∈ range (j + 1), (j.choose i : ℝ) * orders β Z start i * (if i = j then β else Z + orders β Z start (j - i)) := by
  rw [orders, ← Fin.sum_univ_eq_sum_range (fun i => (j.choose i : ℝ) * orders β Z start i * (if i = j then β else Z + orders β Z start (j - i)))]

/-- A positive function whose log has a slope of at most `β` in size grows by at most `e^{Dβ}` over a way `D`. -/
lemma grows (hA : ∀ v, 0 < A v) (d : ∀ v, HasDerivAt A (A v * h v) v) (hb : ∀ v, |v| ≤ D → |h v| ≤ β) {v : ℝ} (hv : |v| ≤ D) : A v ≤ A 0 * exp (D * β) := by
  have D0 : 0 ≤ D := (abs_nonneg v).trans hv
  have l : ∀ v, HasDerivAt (fun v => log (A v)) (h v) v := fun v => ((d v).log (hA v).ne').congr_deriv (by have := (hA v).ne'; field_simp)
  have m := (convex_Icc (-D) D).norm_image_sub_le_of_norm_hasDerivWithin_le (f := fun v => log (A v)) (f' := h) (C := β) (x := 0) (y := v) (fun x _ => (l x).hasDerivWithinAt) (fun x hx => hb x (abs_le.2 hx)) ⟨by linarith, D0⟩ (abs_le.1 hv)
  rw [sub_zero, Real.norm_eq_abs, Real.norm_eq_abs] at m
  have b0 : 0 ≤ β := (abs_nonneg _).trans (hb v hv)
  have q : log (A v) ≤ log (A 0) + D * β := by nlinarith [(abs_le.1 m).2, mul_le_mul_of_nonneg_left hv b0]
  calc A v = exp (log (A v)) := (exp_log (hA v)).symm
    _ ≤ exp (log (A 0) + D * β) := exp_le_exp.2 q
    _ = _ := by rw [exp_add, exp_log (hA 0)]

/-- All derivatives of `A` are bounded by the recursion. -/
lemma orders_bound (cA : ContDiff ℝ ∞ A) (ch : ContDiff ℝ ∞ h) (d : ∀ v, HasDerivAt A (A v * h v) v) {v : ℝ} (h0 : |A v| ≤ start) (h1 : |h v| ≤ β) (h2 : ∀ m, 0 < m → |iteratedDeriv m h v| ≤ Z + |iteratedDeriv m A v|) (j : ℕ) : |iteratedDeriv j A v| ≤ orders β Z start j := by
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    cases j with
    | zero => rw [orders, iteratedDeriv_zero]; exact h0
    | succ j =>
      have e : deriv A = A * h := funext fun v => (d v).deriv
      rw [iteratedDeriv_succ', e, iteratedDeriv_mul (cA.contDiffAt.of_le (mod_cast le_top)) (ch.contDiffAt.of_le (mod_cast le_top)), orders_succ]
      refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i hi => ?_)
      have hi' := mem_range.1 hi
      rw [abs_mul, abs_mul, Nat.abs_cast]
      have a := ih i hi'
      have a0 := (abs_nonneg _).trans a
      refine mul_le_mul (mul_le_mul_of_nonneg_left a (Nat.cast_nonneg _)) ?_ (abs_nonneg _) (mul_nonneg (Nat.cast_nonneg _) a0)
      split_ifs with c
      · rw [c, Nat.sub_self, iteratedDeriv_zero]; exact h1
      · exact (h2 _ (by omega)).trans (by gcongr; exact ih _ (by omega))

/-- What a Taylor sum about 0 leaves out, on either side. -/
lemma taylor_rest (cf : ContDiff ℝ ∞ f) (n : ℕ) {C : ℝ} (hC : ∀ v, |v| ≤ D → |iteratedDeriv (n + 1) f v| ≤ C) {v : ℝ} (hv : |v| ≤ D) : |f v - ∑ j ∈ range (n + 1), iteratedDeriv j f 0 / j ! * v ^ j| ≤ C * |v| ^ (n + 1) / (n + 1)! := by
  by_cases z : v = 0
  · subst z
    rw [sum_range_succ']
    simp
  have t : taylorWithinEval f n (uIcc 0 v) 0 v = ∑ j ∈ range (n + 1), iteratedDeriv j f 0 / j ! * v ^ j := by
    rw [taylor_within_apply]
    refine sum_congr rfl fun j _ => ?_
    rw [iteratedDerivWithin_eq_iteratedDeriv (uniqueDiffOn_uIcc (Ne.symm z)) (cf.contDiffAt.of_le (mod_cast le_top)) left_mem_uIcc, sub_zero, smul_eq_mul]
    ring
  obtain ⟨w, hw, e⟩ := taylor_mean_remainder_lagrange_iteratedDeriv (f := f) (n := n) (Ne.symm z) (cf.contDiffOn.of_le (mod_cast le_top))
  rw [t, sub_zero] at e
  rw [e, abs_div, abs_mul, abs_pow, Nat.abs_cast]
  have : |w| ≤ D := by
    refine le_trans ?_ hv
    rcases le_total 0 v with q | q
    · rw [uIoo_of_le q] at hw; rw [abs_of_pos hw.1, abs_of_nonneg q]; exact hw.2.le
    · rw [uIoo_of_ge q] at hw; rw [abs_of_neg hw.2, abs_of_nonpos q]; linarith [hw.1]
  gcongr; exact hC w this

/-- Many points at once: the terms, and their slopes, from the derivatives at 0. -/
theorem taylor_many (cf : ContDiff ℝ ∞ f) (n : ℕ) {C : ℝ} (hC : ∀ v, |v| ≤ D → |iteratedDeriv (n + 2) f v| ≤ C) {ι : Type*} (s : Finset ι) (w d : ι → ℝ) (hw : ∀ i ∈ s, 0 ≤ w i) (hd : ∀ i ∈ s, |d i| ≤ D) :
    |∑ i ∈ s, w i * f (d i) - ∑ j ∈ range (n + 2), iteratedDeriv j f 0 / j ! * ∑ i ∈ s, w i * d i ^ j| ≤ C * (∑ i ∈ s, w i * |d i| ^ (n + 2)) / (n + 2)! ∧
    |∑ i ∈ s, w i * deriv f (d i) - ∑ j ∈ range (n + 2), iteratedDeriv (j + 1) f 0 / j ! * ∑ i ∈ s, w i * d i ^ j| ≤ 2 * C * (∑ i ∈ s, w i * |d i| ^ (n + 1)) / (n + 1)! := by
  have swap : ∀ (g : ℝ → ℝ) (a : ℕ → ℝ) (N : ℕ), ∑ i ∈ s, w i * g (d i) - ∑ j ∈ range N, a j / j ! * ∑ i ∈ s, w i * d i ^ j = ∑ i ∈ s, w i * (g (d i) - ∑ j ∈ range N, a j / j ! * d i ^ j) := fun g a N => by
    simp only [mul_sub, sum_sub_distrib, mul_sum]
    rw [sum_comm]
    congr 1; exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  constructor
  · rw [swap, mul_sum, sum_div]
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i hi => ?_)
    rw [abs_mul, abs_of_nonneg (hw i hi)]
    refine (mul_le_mul_of_nonneg_left (taylor_rest cf (n + 1) hC (hd i hi)) (hw i hi)).trans_eq ?_
    ring
  · rw [swap (deriv f) (fun j => iteratedDeriv (j + 1) f 0), mul_sum, sum_div]
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i hi => ?_)
    have cd : ContDiff ℝ ∞ (deriv f) := (contDiff_infty_iff_deriv.1 cf).2
    have q := taylor_rest (f := deriv f) cd n (C := C) (D := D) (fun v hv => by rw [← iteratedDeriv_succ']; exact hC v hv) (hd i hi)
    have D0 := (abs_nonneg _).trans (hd i hi)
    have last : |iteratedDeriv (n + 2) f 0 / (n + 1)! * d i ^ (n + 1)| ≤ C * |d i| ^ (n + 1) / (n + 1)! := by
      rw [abs_mul, abs_div, abs_pow, Nat.abs_cast, div_mul_eq_mul_div]
      have := hC 0 (by simpa using D0)
      gcongr
    rw [abs_mul, abs_of_nonneg (hw i hi)]
    have e : deriv f (d i) - ∑ j ∈ range (n + 2), iteratedDeriv (j + 1) f 0 / j ! * d i ^ j = (deriv f (d i) - ∑ j ∈ range (n + 1), iteratedDeriv j (deriv f) 0 / j ! * d i ^ j) - iteratedDeriv (n + 2) f 0 / (n + 1)! * d i ^ (n + 1) := by
      rw [sum_range_succ]; simp only [iteratedDeriv_succ']; ring
    rw [e]
    refine (mul_le_mul_of_nonneg_left ((abs_sub _ _).trans (add_le_add q last)) (hw i hi)).trans_eq ?_
    ring

end Surpyval.GeneralTaylor
