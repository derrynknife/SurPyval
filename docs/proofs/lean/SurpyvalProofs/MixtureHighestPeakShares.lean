import SurpyvalProofs.MixtureHighestPeakShapes

/-!
# The shares of the steepest part

Lemma 1 of `docs/proofs/mixture_highest_peak.rst`. All parts are Weibulls: `W k`, `A k`, `B k` are the weights, the log scales and the shapes.
-/

open Set Filter Topology Real

namespace Surpyval.MixtureHighestPeakShares

set_option linter.unusedSectionVars false

open MixtureHighestPeakTurn MixtureHighestPeakShapes

variable {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq κ] {y n m : ι → ℝ} {W A B : κ → ℝ}

/-- The log-likelihood of the mixture. -/
noncomputable def mixLik (y n m : ι → ℝ) (W A B : κ → ℝ) : ℝ :=
  ∑ i, n i * log (∑ k, W k * dens (A k) (B k) (y i)) + ∑ i, m i * log (∑ k, W k * surv (A k) (B k) (y i))

/-- What the parts other than `k` give a failure and a running unit. -/
noncomputable def othF (y : ι → ℝ) (W A B : κ → ℝ) (k : κ) (i : ι) : ℝ := ∑ j ∈ Finset.univ.erase k, W j * dens (A j) (B j) (y i)
noncomputable def othR (y : ι → ℝ) (W A B : κ → ℝ) (k : κ) (i : ι) : ℝ := ∑ j ∈ Finset.univ.erase k, W j * surv (A j) (B j) (y i)

lemma sum_update (g : ℝ → ℝ → ℝ) (k : κ) (a b : ℝ) : ∑ j, W j * g (Function.update A k a j) (Function.update B k b j) =
    W k * g a b + ∑ j ∈ Finset.univ.erase k, W j * g (A j) (B j) := by
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k), Function.update_self, Function.update_self]
  congr 1
  exact Finset.sum_congr rfl fun j hj => by rw [Function.update_of_ne (Finset.ne_of_mem_erase hj), Function.update_of_ne (Finset.ne_of_mem_erase hj)]

/-- With the other parts held it is the likelihood of the turn. -/
lemma mix_part (k : κ) (p : ℝ × ℝ) : mixLik y n m W (Function.update A k p.1) (Function.update B k p.2) =
    partLik y n m (othF y W A B k) (othR y W A B k) (W k) p := by
  have e1 (i : ι) := sum_update (W := W) (A := A) (B := B) (fun a b => dens a b (y i)) k p.1 p.2
  have e2 (i : ι) := sum_update (W := W) (A := A) (B := B) (fun a b => surv a b (y i)) k p.1 p.2
  simp only [mixLik, partLik, othF, othR, e1, e2]

/-! ## Lemma 1 -/

lemma u_exp {u : ℝ} : u * exp (-u) ≤ exp (-1) := by
  have h := add_one_le_exp (u - 1)
  have e : exp (-1) = exp (-u) * exp (u - 1) := by rw [← exp_add]; congr 1; ring
  rw [e, mul_comm]
  exact mul_le_mul_of_nonneg_left (by linarith) (exp_pos _).le

/-- The density of a part at `yp` over its chance to be running at the earlier `yj`: at most `b / (e (1 - e^(-b (yp - yj))))` for every part with a shape of at most `b`. -/
lemma ratio_bound {a' b' b yj yp : ℝ} (hb' : 0 < b') (hbb : b' ≤ b) (hy : yj < yp) :
    dens a' b' yp ≤ b * exp (-1) / (1 - exp (-(b * (yp - yj)))) * surv a' b' yj := by
  have hb : 0 < b := hb'.trans_le hbb
  set X := exp (zz a' b' yp) with hX
  have X0 : 0 < X := exp_pos _
  have g0 : 0 < yp - yj := sub_pos.mpr hy
  set s' := 1 - exp (-(b' * (yp - yj))) with hs'
  set s := 1 - exp (-(b * (yp - yj))) with hs
  have p' : 0 < s' := sub_pos.mpr (exp_lt_one_iff.mpr (by have := mul_pos hb' g0; linarith))
  have p : 0 < s := sub_pos.mpr (exp_lt_one_iff.mpr (by have := mul_pos hb g0; linarith))
  have ej : exp (zz a' b' yj) = X * (1 - s') := by rw [hs', hX, sub_sub_cancel, ← exp_add]; congr 1; unfold zz; ring
  -- `q / (1 - e^(-q τ))` rises with `q`
  have rise : b' * s ≤ b * s' := by
    have c := convexOn_exp.2 (mem_univ (0 : ℝ)) (mem_univ (-(b * (yp - yj)))) (show 0 ≤ 1 - b' / b by rw [sub_nonneg, div_le_one hb]; exact hbb) (show 0 ≤ b' / b by positivity) (by ring)
    simp only [smul_eq_mul, mul_zero, zero_add, exp_zero, mul_one] at c
    have e : b' / b * -(b * (yp - yj)) = -(b' * (yp - yj)) := by field_simp
    rw [e] at c
    have h2 := mul_le_mul_of_nonneg_left c hb.le
    have e2 : b * (1 - b' / b + b' / b * exp (-(b * (yp - yj)))) = b - b' + b' * exp (-(b * (yp - yj))) := by field_simp
    rw [e2] at h2
    simp only [hs, hs']; linarith
  have h1 : dens a' b' yp = b' * (X * exp (-(X * s'))) * surv a' b' yj := by
    have q1 : exp (zz a' b' yp - exp (zz a' b' yp)) = X * exp (-X) := by rw [sub_eq_add_neg, exp_add]
    have q2 : exp (-X) = exp (-(X * s')) * exp (-(X * (1 - s'))) := by rw [← exp_add]; congr 1; ring
    rw [dens, surv, q1, ej, q2]; ring
  rw [h1]
  refine mul_le_mul_of_nonneg_right ?_ (surv_pos _ _ _).le
  have h2 := u_exp (u := X * s')
  rw [div_eq_mul_inv]
  have h3 : X * exp (-(X * s')) ≤ exp (-1) / s' := by rw [le_div_iff₀ p']; linarith
  refine (mul_le_mul_of_nonneg_left h3 hb'.le).trans ?_
  rw [← div_eq_mul_inv, ← mul_div_assoc, div_le_div_iff₀ p' p]
  have := mul_le_mul_of_nonneg_left rise (exp_pos (-1)).le
  linarith

/-- **Lemma 1** of mixture_highest_peak.rst. `k` is the part with the largest shape `b`; `yj < yp`, `x_p = e^z` at `yp`. Its share in a running unit last seen at `yj` is at most
`e^(x_p - 1) / (x_p (1 - e^(-b (yp - yj))))` times that in a failure at `yp`, and at most `e^(x_p)` times that in a running unit last seen at `yp`. -/
theorem shares_of_steepest (hW : ∀ k, 0 < W k) (hB : ∀ k, 0 < B k) (k : κ) (hk : ∀ j, B j ≤ B k) {j p : ι} (hy : y j < y p) :
    let x := exp (zz (A k) (B k) (y p))
    shareR y (othR y W A B k) (W k) (A k) (B k) j ≤ exp (x - 1) / (x * (1 - exp (-(B k * (y p - y j))))) * shareF y (othF y W A B k) (W k) (A k) (B k) p ∧
      shareR y (othR y W A B k) (W k) (A k) (B k) j ≤ exp x * shareR y (othR y W A B k) (W k) (A k) (B k) p := by
  intro x
  have x0 : 0 < x := exp_pos _
  have b0 := hB k
  have w0 := hW k
  have τ0 : 0 < B k * (y p - y j) := mul_pos b0 (sub_pos.mpr hy)
  set s := 1 - exp (-(B k * (y p - y j))) with hs
  have s0 : 0 < s := sub_pos.mpr (exp_lt_one_iff.mpr (by linarith))
  have s1 : s ≤ 1 := by have := exp_pos (-(B k * (y p - y j))); simp only [hs]; linarith
  have oj : 0 ≤ othR y W A B k j := Finset.sum_nonneg fun i _ => (mul_pos (hW i) (surv_pos _ _ _)).le
  have op : 0 ≤ othF y W A B k p := Finset.sum_nonneg fun i _ => (mul_pos (hW i) (dens_pos (hB i) _ _)).le
  have op' : 0 ≤ othR y W A B k p := Finset.sum_nonneg fun i _ => (mul_pos (hW i) (surv_pos _ _ _)).le
  have dp := dens_pos b0 (A k) (y p)
  have sj := surv_pos (A k) (B k) (y j)
  have sj1 : surv (A k) (B k) (y j) ≤ 1 := exp_le_one_iff.mpr (neg_nonpos.mpr (exp_pos _).le)
  -- the share at `yj` is at most `w / (w + o')`
  have low : shareR y (othR y W A B k) (W k) (A k) (B k) j ≤ W k / (W k + othR y W A B k j) := by
    unfold shareR
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    have := mul_le_mul_of_nonneg_left sj1 (mul_nonneg w0.le oj)
    nlinarith
  constructor
  · refine low.trans ?_
    set C := B k * exp (-1) / s with hC
    have C0 : 0 < C := by positivity
    have oC : othF y W A B k p ≤ C * othR y W A B k j := by
      unfold othF othR
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun i _ => ?_
      have := mul_le_mul_of_nonneg_left (ratio_bound (a' := A i) (hB i) (hk i) hy) (hW i).le
      linarith
    have dform : dens (A k) (B k) (y p) = B k * (x * exp (-x)) := by unfold dens; rw [sub_eq_add_neg, exp_add]
    have Kd : exp (x - 1) / (x * s) * dens (A k) (B k) (y p) = C := by
      rw [dform, hC, sub_eq_add_neg, exp_add, exp_neg x]
      have := exp_pos x
      field_simp
    have dC : dens (A k) (B k) (y p) ≤ C := by
      rw [dform, hC, le_div_iff₀ s0]
      have h1 := mul_le_mul_of_nonneg_left (u_exp (u := x)) b0.le
      have h2 : B k * (x * exp (-x)) * s ≤ B k * (x * exp (-x)) * 1 := mul_le_mul_of_nonneg_left s1 (by positivity)
      linarith
    unfold shareF
    have e : exp (x - 1) / (x * s) * (W k * dens (A k) (B k) (y p) / (W k * dens (A k) (B k) (y p) + othF y W A B k p)) =
        W k * C / (W k * dens (A k) (B k) (y p) + othF y W A B k p) := by rw [← Kd]; ring
    rw [e, div_le_div_iff₀ (by positivity) (by positivity)]
    have h1 := mul_le_mul_of_nonneg_left dC w0.le
    have h2 : W k * dens (A k) (B k) (y p) + othF y W A B k p ≤ C * (W k + othR y W A B k j) := by linarith
    have := mul_le_mul_of_nonneg_left h2 w0.le
    linarith
  · refine low.trans ?_
    have oo : othR y W A B k p ≤ othR y W A B k j := by
      unfold othR
      refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hW i).le
      exact exp_le_exp.mpr (neg_le_neg (exp_le_exp.mpr (mul_le_mul_of_nonneg_left (by linarith) (hB i).le)))
    have sp : surv (A k) (B k) (y p) = exp (-x) := rfl
    have sp0 := surv_pos (A k) (B k) (y p)
    have sp1 : surv (A k) (B k) (y p) ≤ 1 := exp_le_one_iff.mpr (neg_nonpos.mpr (exp_pos _).le)
    have e0 : exp x * surv (A k) (B k) (y p) = 1 := by rw [sp, ← exp_add]; simp
    unfold shareR
    have e : exp x * (W k * surv (A k) (B k) (y p) / (W k * surv (A k) (B k) (y p) + othR y W A B k p)) = W k / (W k * surv (A k) (B k) (y p) + othR y W A B k p) := by
      rw [← mul_div_assoc]; congr 1; linear_combination W k * e0
    rw [e]
    refine div_le_div_of_nonneg_left w0.le (by positivity) ?_
    have := mul_le_mul_of_nonneg_left sp1 w0.le
    linarith

end Surpyval.MixtureHighestPeakShares

#print axioms Surpyval.MixtureHighestPeakShares.shares_of_steepest
