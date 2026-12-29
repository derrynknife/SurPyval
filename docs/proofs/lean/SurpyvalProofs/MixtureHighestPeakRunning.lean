import SurpyvalProofs.MixtureHighestPeakShapes

/-!
# A limit for the shapes: running units too

Lemma 1, Theorem 4 and "The other edges with running units" of `docs/proofs/mixture_highest_peak.rst`. All parts are Weibulls: `W k`, `A k`, `B k` are the weights, the log scales and the shapes.
-/

open Set Filter Topology Real

namespace Surpyval.MixtureHighestPeakRunning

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

/-! ## Numbers -/

lemma e4 : exp (-4) ≤ 0.018318 := by
  refine exp_neg_le (by norm_num) ?_
  have h := exp_ge (show (0 : ℝ) ≤ 2 by norm_num)
  have e : exp 4 = exp 2 ^ 2 := by rw [← exp_natCast_mul]; norm_num
  rw [e]
  have h2 : (7.38897 : ℝ) ≤ exp 2 := by norm_num at h ⊢; linarith
  exact le_trans (by norm_num) (pow_le_pow_left₀ (by norm_num) h2 2)

lemma exp_le_num {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1) :
    exp x ≤ 1 + x + x ^ 2 / 2 + x ^ 3 / 6 + x ^ 4 / 24 + x ^ 5 / 120 + x ^ 6 / 720 + x ^ 7 / 5040 + x ^ 8 / 40320 + x ^ 9 / 362880 + x ^ 10 * 11 / 36288000 := by
  have h := Real.exp_bound' h0 h1 (n := 10) (by norm_num)
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at h
  push_cast at h; norm_num at h ⊢; linarith

lemma e36 : exp 3.6 < 36.6 := by
  have h := exp_le_num (show (0 : ℝ) ≤ 0.9 by norm_num) (by norm_num)
  have e : exp 3.6 = exp 0.9 ^ 4 := by rw [← exp_natCast_mul]; norm_num
  rw [e]
  have h2 : exp 0.9 ≤ 2.45961 := by norm_num at h ⊢; linarith
  exact lt_of_le_of_lt (pow_le_pow_left₀ (exp_pos _).le h2 4) (by norm_num)

lemma e26 : exp 2.6 ≤ 13.464 := by
  have h := exp_le_num (show (0 : ℝ) ≤ 0.65 by norm_num) (by norm_num)
  have e : exp 2.6 = exp 0.65 ^ 4 := by rw [← exp_natCast_mul]; norm_num
  rw [e]
  have h2 : exp 0.65 ≤ 1.915541 := by norm_num at h ⊢; linarith
  exact (pow_le_pow_left₀ (exp_pos _).le h2 4).trans (by norm_num)

lemma e0489 : exp 0.489 ≤ 1.6307 := by
  have h := exp_le_num (show (0 : ℝ) ≤ 0.489 by norm_num) (by norm_num)
  norm_num at h ⊢; linarith

/-- `τ e^(-τ)` and `τ² e^(-τ)` fall from `L ≥ 2` on. -/
lemma falling {L τ : ℝ} (hL : 2 ≤ L) (h : L ≤ τ) : τ * exp (-τ) ≤ L * exp (-L) ∧ τ ^ 2 * exp (-τ) ≤ L ^ 2 * exp (-L) := by
  have L0 : 0 < L := by linarith
  have h1 := add_one_le_exp ((τ - L) / 2)
  have e : exp (-L) = exp (-τ) * exp ((τ - L) / 2) ^ 2 := by rw [← exp_natCast_mul, ← exp_add]; congr 1; push_cast; ring
  have g : τ ≤ L * exp ((τ - L) / 2) := by
    have := mul_le_mul_of_nonneg_left h1 L0.le
    nlinarith
  have q1 : 1 ≤ exp ((τ - L) / 2) := one_le_exp_iff.mpr (by linarith)
  have q0 := exp_pos (-τ)
  constructor
  · have g' : τ ≤ L * exp ((τ - L) / 2) ^ 2 := g.trans (mul_le_mul_of_nonneg_left (by nlinarith) L0.le)
    rw [e]
    have := mul_le_mul_of_nonneg_right g' q0.le
    linarith
  · have g2 := pow_le_pow_left₀ (L0.le.trans h) g 2
    rw [e]
    have := mul_le_mul_of_nonneg_right g2 q0.le
    rw [mul_pow] at this
    linarith

/-! ## Theorem 4 -/

/-- The data of Theorem 4: at each age failures or running units, or both, and `n₀ > 0` the least number of either at one age; `ν n₀` the largest number of failures at one. -/
structure Counts (y n m : ι → ℝ) (n₀ ν : ℝ) : Prop where
  inj : Function.Injective y
  n₀_pos : 0 < n₀
  n_or : ∀ i, n i = 0 ∨ n₀ ≤ n i
  m_or : ∀ i, m i = 0 ∨ n₀ ≤ m i
  some : ∀ i, n i ≠ 0 ∨ m i ≠ 0
  most : ∀ i, n i ≤ ν * n₀
  failure : ∃ i, n i ≠ 0

/-! The numbers of the proof, a row at a time. -/

lemma before4 {τ xp x u ν r : ℝ} (h1 : ν + 3 ≤ τ) (hν : 1 ≤ ν) (xb : xp ≤ 1.36) (h2 : x = xp * exp (-τ)) (e : u = τ * (1 - x) - 1) (R : r * u ≤ ν + 0.2077) :
    0.2077 * u ≤ (1 - r) * u ^ 2 - (1 + u) - τ ^ 2 * x := by
  obtain ⟨f1, f2⟩ := falling (show (2 : ℝ) ≤ 4 by norm_num) (show 4 ≤ τ by linarith)
  have τ0 : 0 < τ := by linarith
  have g1 : τ * x ≤ 0.0997 := by
    have : τ * x = xp * (τ * exp (-τ)) := by rw [h2]; ring
    rw [this]
    have := mul_le_mul xb (f1.trans (mul_le_mul_of_nonneg_left e4 (by norm_num))) (by positivity) (by norm_num)
    norm_num at this ⊢; linarith
  have g2 : τ ^ 2 * x ≤ 0.3987 := by
    have : τ ^ 2 * x = xp * (τ ^ 2 * exp (-τ)) := by rw [h2]; ring
    rw [this]
    have := mul_le_mul xb (f2.trans (mul_le_mul_of_nonneg_left e4 (by norm_num))) (by positivity) (by norm_num)
    norm_num at this ⊢; linarith
  have u1 : ν + 1.9003 ≤ u := by rw [e]; linarith
  have q1 : 0.4849 ≤ u - r * u - 1.2077 := by linarith
  have q2 := mul_le_mul (show 2.9003 ≤ u by linarith) q1 (by norm_num) (by linarith)
  have e2 : (1 - r) * u ^ 2 - (1 + u) - τ ^ 2 * x - 0.2077 * u = u * (u - r * u - 1.2077) - 1 - τ ^ 2 * x := by ring
  have : 0 ≤ u * (u - r * u - 1.2077) - 1 - τ ^ 2 * x := by norm_num at q2; linarith
  linarith

lemma after4 {t x u ν r : ℝ} (h1 : ν + 3 ≤ t) (hν : 1 ≤ ν) (h2 : 3.6 < x) (e0 : u = t * (x - 1) - 1) (R : r * u ≤ ν + 0.2077) :
    0.2077 * u ≤ (1 - r) * u ^ 2 - (1 + u) - t ^ 2 * x := by
  have e : t ^ 2 * x = t * (u + 1 + t) := by rw [e0]; ring
  have t4 : 4 ≤ t := by linarith
  have u1 : 2.6 * t - 1 ≤ u := by rw [e0]; nlinarith
  rw [e]
  have q1 : 0.6 * t + 0.5846 ≤ u - r * u - 1.2077 - t := by linarith
  have q2 := mul_le_mul u1 q1 (by linarith) (by linarith)
  nlinarith

lemma running4 {t x ν ρ : ℝ} (h1 : ν + 3 ≤ t) (hν : 1 ≤ ν) (h2 : 3.6 < x) (R : ρ * (t * x) ≤ ν + 0.2077) :
    0.2077 * (t * x) ≤ (1 - ρ) * (t * x) ^ 2 - (t + t ^ 2) * x := by
  set v := t * x with hv
  have v1 : 3.6 * t ≤ v := by simp only [hv]; nlinarith
  have e : (t + t ^ 2) * x = v * (1 + t) := by simp only [hv]; ring
  rw [e]
  have q1 : 0.2077 ≤ v - ρ * v - 1 - t := by linarith
  have q2 := mul_le_mul_of_nonneg_left q1 (show 0 ≤ v by linarith)
  linarith

lemma early4 {L τ x u : ℝ} (hL : 4 ≤ L) (h1 : L ≤ τ) (h2 : x ≤ 0.066) (e : u = τ * (1 - x) - 1) : 2.73 < u ∧ (1 - x) * (L - 1.08) ≤ u ∧ 1 - x ≤ 0.342 * u := by
  have h3 := mul_le_mul_of_nonneg_right h1 (show 0 ≤ 1 - x by linarith)
  have h4 := mul_le_mul_of_nonneg_right hL (show 0 ≤ 1 - x by linarith)
  rw [e]
  refine ⟨by linarith, by linarith, by linarith⟩

lemma cap4 {n₀ N R P V E L ν np : ℝ} (n₀0 : 0 < n₀) (L0 : 0 < L) (hνL : ν ≤ L) (ν1 : 1 ≤ ν) (E0 : 0 ≤ E) (Eb : E < 0.2077) (V1 : L * V ≤ E * P) (hP : P ≤ np) (hnp : np ≤ ν * n₀) (hN : n₀ ≤ N)
    (h : N * R ≤ P + V) : R ≤ ν + 0.2077 := by
  have N0 : 0 < N := n₀0.trans_le hN
  have h1 : V ≤ E / L * P := by rw [div_mul_eq_mul_div, le_div_iff₀ L0]; linarith
  have h2 : P ≤ ν * N := (hP.trans hnp).trans (mul_le_mul_of_nonneg_left hN (by linarith))
  have h3 : E / L * ν ≤ 0.2077 := by
    rw [div_mul_eq_mul_div, div_le_iff₀ L0]
    have := mul_le_mul_of_nonneg_left hνL E0
    have := mul_lt_mul_of_pos_right Eb L0
    linarith
  have g := div_nonneg E0 L0.le
  have h5 := mul_le_mul_of_nonneg_left h2 g
  have h6 := mul_le_mul_of_nonneg_left h3 N0.le
  have h4 : N * R ≤ N * (ν + 0.2077) := by linarith
  exact le_of_mul_le_mul_left h4 N0

section steepest
variable {n₀ ν w a b L : ℝ} {o o' : ι → ℝ}

set_option maxHeartbeats 1600000 in
/-- The middle of the proof of Theorem 4, for the steepest part: at a peak not all different ages are `L` or more apart in `t`, if `L ≥ ν + 3` and `e^L ≥ 8 (m / n₀) L²`. The two bounds of Lemma 1 are
hypotheses. -/
lemma steepest_limit (hc : Counts y n m n₀ ν) (hR : Rows n m o o') (hw : 0 < w) (hb : 0 < b) (hm : IsLocalMax (partLik y n m o o' w) (a, b))
    (l1 : ∀ j p, y j < y p → shareR y o' w a b j ≤ exp (exp (zz a b (y p)) - 1) / (exp (zz a b (y p)) * (1 - exp (-(b * (y p - y j))))) * shareF y o w a b p)
    (l2 : ∀ j p, y j < y p → shareR y o' w a b j ≤ exp (exp (zz a b (y p))) * shareR y o' w a b p)
    (hL : ν + 3 ≤ L) (hL2 : 8 * (∑ i, m i) * L ^ 2 ≤ n₀ * exp L) (hfar : ∀ i j, i ≠ j → L ≤ |b * (y j - y i)|) : False := by
  classical
  have n₀0 := hc.n₀_pos
  obtain ⟨s1, s2⟩ := peak_slopes hR hw hb hm
  set r := shareF y o w a b with hr'
  set ρ := shareR y o' w a b with hρ'
  set x := fun i => exp (zz a b (y i)) with hx
  have x0 (i : ι) : 0 < x i := exp_pos _
  have hr (i : ι) : 0 < r i ∧ r i ≤ 1 := share_mem (mul_pos hw (dens_pos hb a (y i))) (hR.o0 i)
  have hρ (i : ι) : 0 < ρ i ∧ ρ i ≤ 1 := share_mem (mul_pos hw (surv_pos a b (y i))) (hR.o0' i)
  have ν1 : 1 ≤ ν := by
    obtain ⟨i, hi⟩ := hc.failure
    have h1 := (hc.n_or i).resolve_left hi
    have h2 := h1.trans (hc.most i)
    by_contra h; push Not at h
    have := mul_lt_mul_of_pos_right h n₀0
    linarith
  have L4 : 4 ≤ L := by linarith
  have L0 : 0 < L := by linarith
  -- some failure has `x ≤ 1`
  have start : ∃ i, x i ≤ 3.6 := by
    by_contra h; push Not at h
    obtain ⟨i, hi⟩ := hc.failure
    have ni : 0 < n i := n₀0.trans_le ((hc.n_or i).resolve_left hi)
    have : ∑ i, n i * (r i * (1 - x i)) < 0 := Finset.sum_neg' (fun i _ => mul_nonpos_of_nonneg_of_nonpos (hR.n0 i) (mul_nonpos_of_nonneg_of_nonpos (hr i).1.le (by linarith [h i])))
      ⟨i, Finset.mem_univ i, mul_neg_of_pos_of_neg ni (mul_neg_of_pos_of_neg (hr i).1 (by linarith [h i]))⟩
    have : 0 ≤ ∑ i, m i * (ρ i * x i) := Finset.sum_nonneg fun i _ => mul_nonneg (hR.m0 i) (mul_pos (hρ i).1 (x0 i)).le
    linarith
  obtain ⟨p, hp, hmax⟩ : ∃ p, x p ≤ 3.6 ∧ ∀ i, x i ≤ 3.6 → y i ≤ y p := by
    obtain ⟨i, hi⟩ := start
    obtain ⟨p, hp, h⟩ := (Finset.univ.filter fun i => x i ≤ 3.6).exists_max_image y ⟨i, by simp [hi]⟩
    exact ⟨p, by simpa using hp, fun i hi => h i (by simp [hi])⟩
  obtain ⟨s2, s3⟩ := s2 (y p)
  set t := fun i => b * (y i - y p) with ht
  have xt (i : ι) : x i = x p * exp (t i) := by simp only [hx, ht, zz]; rw [← exp_add]; congr 1; ring
  have tp : t p = 0 := by simp [ht]
  set bef := Finset.univ.filter fun i => y i < y p with hbef
  set aft := Finset.univ.filter fun i => y p < y i with haft
  have split (f : ι → ℝ) : ∑ i, f i = f p + (∑ i ∈ bef, f i + ∑ i ∈ aft, f i) := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ p)]
    congr 1
    rw [hbef, haft, ← Finset.sum_union]
    · refine Finset.sum_congr ?_ fun _ _ => rfl
      ext i
      simp only [Finset.mem_erase, Finset.mem_univ, and_true, Finset.mem_union, Finset.mem_filter, true_and]
      exact ⟨fun h => lt_or_gt_of_ne fun h' => h (hc.inj h'), fun h h' => by rw [h'] at h; simp at h⟩
    · rw [Finset.disjoint_filter]; exact fun i _ h1 h2 => lt_asymm h1 h2
  have B1 {i : ι} (hi : i ∈ bef) : L ≤ -t i ∧ x i = x p * exp (-(-t i)) ∧ x i ≤ 0.066 := by
    have h : y i < y p := by simpa [hbef] using hi
    have h1 : t i < 0 := mul_neg_of_pos_of_neg hb (sub_neg.mpr h)
    have h2 := hfar p i (fun h' => by rw [h'] at h; simp at h)
    change L ≤ |t i| at h2
    rw [abs_of_neg h1] at h2
    refine ⟨h2, by rw [neg_neg]; exact xt i, ?_⟩
    rw [xt]
    have h3 : exp (t i) ≤ 0.018318 := (exp_le_exp.mpr (by linarith)).trans e4
    refine (mul_le_mul hp h3 (exp_pos _).le (by norm_num)).trans (by norm_num)
  have A1 {i : ι} (hi : i ∈ aft) : L ≤ t i ∧ 3.6 < x i := by
    have h : y p < y i := by simpa [haft] using hi
    have h1 : 0 < t i := mul_pos hb (sub_pos.mpr h)
    have h2 := hfar p i (fun h' => by rw [h'] at h; simp at h)
    change L ≤ |t i| at h2
    rw [abs_of_pos h1] at h2
    exact ⟨h2, by by_contra h'; push Not at h'; exact absurd h (not_lt.mpr (hmax i h'))⟩
  set u := fun i => t i * (x i - 1) - 1 with hu
  have uB {i : ι} (hi : i ∈ bef) : 2.73 < u i ∧ (1 - x i) * (L - 1.08) ≤ u i ∧ 1 - x i ≤ 0.342 * u i := by
    obtain ⟨h1, -, h2⟩ := B1 hi
    exact early4 L4 h1 h2 (by simp only [hu]; ring)
  have uA {i : ι} (hi : i ∈ aft) : 9.4 ≤ u i := by
    obtain ⟨h1, h2⟩ := A1 hi
    simp only [hu]; nlinarith
  set P := n p * r p with hP
  set V := ∑ i ∈ bef, m i * (ρ i * (-t i * x i)) with hV
  have V0 : 0 ≤ V := Finset.sum_nonneg fun i hi => mul_nonneg (hR.m0 i) (mul_nonneg (hρ i).1.le (mul_nonneg (by linarith [(B1 hi).1]) (x0 i).le))
  set FB := ∑ i ∈ bef, n i * (r i * u i) with hFB
  set FA := ∑ i ∈ aft, n i * (r i * u i) with hFA
  set RA := ∑ i ∈ aft, m i * (ρ i * (t i * x i)) with hRA
  have tB (i : ι) (hi : i ∈ bef) : 0 ≤ n i * (r i * u i) := mul_nonneg (hR.n0 i) (mul_nonneg (hr i).1.le (by linarith [(uB hi).1]))
  have tA (i : ι) (hi : i ∈ aft) : 0 ≤ n i * (r i * u i) := mul_nonneg (hR.n0 i) (mul_nonneg (hr i).1.le (by linarith [uA hi]))
  have tR (i : ι) (hi : i ∈ aft) : 0 ≤ m i * (ρ i * (t i * x i)) := mul_nonneg (hR.m0 i) (mul_nonneg (hρ i).1.le (mul_nonneg (by linarith [(A1 hi).1]) (x0 i).le))
  have FB0 := Finset.sum_nonneg tB
  have FA0 := Finset.sum_nonneg tA
  have RA0 := Finset.sum_nonneg tR
  -- the balance
  have bal : P + V = FB + FA + RA := by
    unfold turn1 at s2
    rw [split, split (fun i => m i * _)] at s2
    have e1 : n p * (r p * (1 + b * (y p - y p) * (1 - exp (zz a b (y p))))) = P := by simp [hP]
    have e2 : m p * (ρ p * -(b * (y p - y p) * exp (zz a b (y p)))) = 0 := by simp
    have e3 (S : Finset ι) : ∑ i ∈ S, n i * (r i * (1 + b * (y i - y p) * (1 - exp (zz a b (y i))))) = -∑ i ∈ S, n i * (r i * u i) := by
      rw [← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun i _ => by simp only [hu, ht, hx]; ring
    have e4 : ∑ i ∈ bef, m i * (ρ i * -(b * (y i - y p) * exp (zz a b (y i)))) = V := Finset.sum_congr rfl fun i _ => by simp only [ht, hx]; ring
    have e5 : ∑ i ∈ aft, m i * (ρ i * -(b * (y i - y p) * exp (zz a b (y i)))) = -RA := by
      rw [hRA, ← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun i _ => by simp only [ht, hx]; ring
    rw [e1, e2, e3, e3, e4, e5] at s2; linarith
  -- the slope along `c`, before `yp`
  have slope : m p * (ρ p * x p) ≤ P * (1 - x p) + ∑ i ∈ bef, n i * (r i * (1 - x i)) := by
    rw [split] at s1
    have h1 : ∑ i ∈ aft, n i * (r i * (1 - x i)) ≤ 0 := Finset.sum_nonpos fun i hi => mul_nonpos_of_nonneg_of_nonpos (hR.n0 i) (mul_nonpos_of_nonneg_of_nonpos (hr i).1.le (by linarith [(A1 hi).2]))
    have h2 : m p * (ρ p * x p) ≤ ∑ i, m i * (ρ i * x i) := Finset.single_le_sum (f := fun i => m i * (ρ i * x i)) (fun i _ => mul_nonneg (hR.m0 i) (mul_pos (hρ i).1 (x0 i)).le) (Finset.mem_univ p)
    simp only [hx] at h1 h2 s1 ⊢
    simp only [hP]; linarith
  set Mt := ∑ i, m i with hMt
  have Mt0 : 0 ≤ Mt := Finset.sum_nonneg fun i _ => hR.m0 i
  have MB : ∑ i ∈ bef, m i ≤ Mt := Finset.sum_le_univ_sum_of_nonneg hR.m0
  have small : Mt * (L ^ 2 * exp (-L)) ≤ n₀ / 8 := by
    have : exp L * exp (-L) = 1 := by rw [← exp_add]; simp
    have h := mul_le_mul_of_nonneg_right hL2 (exp_pos (-L)).le
    have e : n₀ * exp L * exp (-L) = n₀ := by rw [mul_assoc, this, mul_one]
    rw [e] at h; linarith
  -- Step 1: there is a failure at `yp`
  have np : n₀ ≤ n p := by
    refine (hc.n_or p).resolve_left fun h0 => ?_
    have mp : n₀ ≤ m p := (hc.m_or p).resolve_left ((hc.some p).resolve_left (not_not.mpr h0))
    have P0 : P = 0 := by rw [hP, h0, zero_mul]
    rw [P0, zero_mul, zero_add] at slope
    rw [P0, zero_add] at bal
    set c := ρ p * x p with hc'
    have c0 : 0 < c := mul_pos (hρ p).1 (x0 p)
    have v1 : V ≤ 36.6 * c * (Mt * (L * exp (-L))) := by
      have : V ≤ ∑ i ∈ bef, m i * (36.6 * c * (L * exp (-L))) := by
        refine Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left ?_ (hR.m0 i)
        obtain ⟨h1, h2, h3⟩ := B1 hi
        have h4 := l2 i p (by simpa [hbef] using hi)
        have h5 : ρ i ≤ 36.6 * ρ p := h4.trans (mul_le_mul_of_nonneg_right ((exp_le_exp.mpr hp).trans e36.le) (hρ p).1.le)
        have h6 := (falling (by linarith) h1).1
        rw [h2]
        have h7 : -t i * (x p * exp (-(-t i))) ≤ x p * (L * exp (-L)) := by
          have := mul_le_mul_of_nonneg_left h6 (x0 p).le; linarith
        have h8 : 0 ≤ -t i * (x p * exp (-(-t i))) := mul_nonneg (by linarith) (mul_pos (x0 p) (exp_pos _)).le
        have := mul_le_mul h5 h7 h8 (mul_nonneg (by norm_num) (hρ p).1.le)
        simp only [hc']; linarith
      refine this.trans ?_
      rw [← Finset.sum_mul]
      have := mul_le_mul_of_nonneg_right MB (show 0 ≤ 36.6 * c * (L * exp (-L)) by positivity)
      linarith
    have v2 : (L - 1.08) * (m p * c) ≤ V := by
      have h1 : (L - 1.08) * ∑ i ∈ bef, n i * (r i * (1 - x i)) ≤ FB := by
        rw [Finset.mul_sum]
        refine Finset.sum_le_sum fun i hi => ?_
        have := mul_le_mul_of_nonneg_left (uB hi).2.1 (mul_nonneg (hR.n0 i) (hr i).1.le)
        linarith
      have h2 := mul_le_mul_of_nonneg_left slope (show 0 ≤ L - 1.08 by linarith)
      linarith
    have v3 : Mt * (L * exp (-L)) ≤ n₀ / 32 := by
      have h1 : L * (Mt * (L * exp (-L))) ≤ n₀ / 8 := by have e : L * (Mt * (L * exp (-L))) = Mt * (L ^ 2 * exp (-L)) := by ring
                                                         rw [e]; exact small
      have h2 : 0 ≤ Mt * (L * exp (-L)) := by positivity
      nlinarith
    have v4 : 2.92 * (n₀ * c) ≤ (L - 1.08) * (m p * c) := mul_le_mul (by linarith) (mul_le_mul_of_nonneg_right mp c0.le) (by positivity) (by linarith)
    have v5 := mul_le_mul_of_nonneg_left v3 (show 0 ≤ 36.6 * c by positivity)
    have := mul_pos n₀0 c0
    nlinarith
  have P0 : 0 < P := mul_pos (n₀0.trans_le np) (hr p).1
  -- Step 2
  have one4 : 0.98168 ≤ 1 - exp (-L) := by have := (exp_le_exp.mpr (show -L ≤ -4 by linarith)).trans e4; linarith
  -- `E` stands for `L² η`
  set E := Mt / n p * (exp (x p - 1) * (L ^ 2 * exp (-L)) / (1 - exp (-L))) with hE
  have E1 {q : ℝ} (hq : exp (x p - 1) ≤ q) (q0 : 0 ≤ q) : E ≤ q / 7.85344 := by
    have h1 : Mt / n p * (L ^ 2 * exp (-L)) ≤ 1 / 8 := by
      rw [div_mul_eq_mul_div, div_le_iff₀ (by linarith)]; linarith
    have h2 : 0 ≤ Mt / n p * (L ^ 2 * exp (-L)) := by have : 0 < n p := by linarith
                                                      positivity
    have e : E = exp (x p - 1) * (Mt / n p * (L ^ 2 * exp (-L))) / (1 - exp (-L)) := by simp only [hE]; ring
    rw [e]
    have h3 := mul_le_mul hq h1 h2 q0
    calc exp (x p - 1) * (Mt / n p * (L ^ 2 * exp (-L))) / (1 - exp (-L)) ≤ q * (1 / 8) / 0.98168 := div_le_div₀ (by positivity) h3 (by norm_num) one4
      _ = q / 7.85344 := by ring
  have E0 : 0 ≤ E := by have : 0 < n p := by linarith
                        have : 0 < 1 - exp (-L) := by linarith
                        positivity
  -- Lemma 1 for the running units before `yp`
  have rb {i : ι} (hi : i ∈ bef) : ρ i * x i ≤ r p * (exp (x p - 1) * exp (-(-t i)) / (1 - exp (-L))) := by
    obtain ⟨h1, h2, -⟩ := B1 hi
    have h3 := l1 i p (by simpa [hbef] using hi)
    have e : -(b * (y p - y i)) = -(-t i) := by simp only [ht]; ring
    rw [e] at h3
    have h4 := mul_le_mul_of_nonneg_right h3 (x0 i).le
    refine h4.trans ?_
    have q1 : 1 - exp (-L) ≤ 1 - exp (-(-t i)) := by have := exp_le_exp.mpr (show -(-t i) ≤ -L by linarith); linarith
    have q0 : 0 < 1 - exp (-L) := by linarith
    have q0' := q0.trans_le q1
    have e2 : exp (x p - 1) / (x p * (1 - exp (-(-t i)))) * r p * x i = r p * (exp (x p - 1) * exp (-(-t i)) / (1 - exp (-(-t i)))) := by
      rw [h2]; have := x0 p; field_simp
    change exp (x p - 1) / (x p * (1 - exp (-(-t i)))) * r p * x i ≤ _
    rw [e2]
    exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left (by positivity) q0 q1) (hr p).1.le
  have Q0 : 0 < 1 - exp (-L) := by linarith
  have V1 : L * V ≤ E * P := by
    have h : V ≤ ∑ i ∈ bef, m i * (r p * (exp (x p - 1) * (L * exp (-L)) / (1 - exp (-L)))) := by
      refine Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left ?_ (hR.m0 i)
      obtain ⟨h1, -, -⟩ := B1 hi
      have h2 := mul_le_mul_of_nonneg_left (rb hi) (show 0 ≤ -t i by linarith)
      have h3 := (falling (by linarith) h1).1
      have h4 := mul_le_mul_of_nonneg_left h3 (show 0 ≤ r p * exp (x p - 1) / (1 - exp (-L)) by have := (hr p).1; positivity)
      calc ρ i * (-t i * x i) = -t i * (ρ i * x i) := by ring
        _ ≤ -t i * (r p * (exp (x p - 1) * exp (-(-t i)) / (1 - exp (-L)))) := h2
        _ = r p * exp (x p - 1) / (1 - exp (-L)) * (-t i * exp (-(-t i))) := by ring
        _ ≤ r p * exp (x p - 1) / (1 - exp (-L)) * (L * exp (-L)) := h4
        _ = _ := by ring
    rw [← Finset.sum_mul] at h
    have k0 : 0 ≤ r p * (exp (x p - 1) * (L * exp (-L)) / (1 - exp (-L))) := by have := (hr p).1; positivity
    have h5 := mul_le_mul_of_nonneg_left (h.trans (mul_le_mul_of_nonneg_right MB k0)) L0.le
    refine h5.trans (le_of_eq ?_)
    have : n p ≠ 0 := by linarith
    simp only [hE, hP]; field_simp
  have W1 : ∑ i ∈ bef, m i * (ρ i * (t i ^ 2 * x i)) ≤ E * P := by
    have h : ∑ i ∈ bef, m i * (ρ i * (t i ^ 2 * x i)) ≤ ∑ i ∈ bef, m i * (r p * (exp (x p - 1) * (L ^ 2 * exp (-L)) / (1 - exp (-L)))) := by
      refine Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left ?_ (hR.m0 i)
      obtain ⟨h1, -, -⟩ := B1 hi
      have h2 := mul_le_mul_of_nonneg_left (rb hi) (sq_nonneg (t i))
      have h3 := (falling (by linarith) h1).2
      rw [neg_sq] at h3
      have h4 := mul_le_mul_of_nonneg_left h3 (show 0 ≤ r p * exp (x p - 1) / (1 - exp (-L)) by have := (hr p).1; positivity)
      calc ρ i * (t i ^ 2 * x i) = t i ^ 2 * (ρ i * x i) := by ring
        _ ≤ t i ^ 2 * (r p * (exp (x p - 1) * exp (-(-t i)) / (1 - exp (-L)))) := h2
        _ = r p * exp (x p - 1) / (1 - exp (-L)) * (t i ^ 2 * exp (-(-t i))) := by ring
        _ ≤ r p * exp (x p - 1) / (1 - exp (-L)) * (L ^ 2 * exp (-L)) := h4
        _ = _ := by ring
    rw [← Finset.sum_mul] at h
    have k0 : 0 ≤ r p * (exp (x p - 1) * (L ^ 2 * exp (-L)) / (1 - exp (-L))) := by have := (hr p).1; positivity
    refine (h.trans (mul_le_mul_of_nonneg_right MB k0)).trans (le_of_eq ?_)
    have : n p ≠ 0 := by linarith
    simp only [hE, hP]; field_simp
  have xpE : x p - 1 ≤ 0.342 * (1 + E / 4) := by
    have h1 : ∑ i ∈ bef, n i * (r i * (1 - x i)) ≤ 0.342 * FB := by
      rw [hFB, Finset.mul_sum]
      refine Finset.sum_le_sum fun i hi => ?_
      have g4 := (uB hi).2.2
      have := mul_le_mul_of_nonneg_left g4 (mul_nonneg (hR.n0 i) (hr i).1.le)
      linarith
    have h2 : 0 ≤ m p * (ρ p * x p) := mul_nonneg (hR.m0 p) (mul_pos (hρ p).1 (x0 p)).le
    have h3 : V ≤ E / 4 * P := by nlinarith
    have h4 : P * (x p - 1) ≤ P * (0.342 * (1 + E / 4)) := by nlinarith
    exact le_of_mul_le_mul_left h4 P0
  have Ea : E ≤ 1.7145 := (E1 ((exp_le_exp.mpr (by linarith)).trans e26) (by norm_num)).trans (by norm_num)
  have xa : x p - 1 ≤ 0.489 := by linarith
  have Eb : E < 0.2077 := lt_of_le_of_lt (E1 ((exp_le_exp.mpr xa).trans e0489) (by norm_num)) (by norm_num)
  have xb : x p ≤ 1.36 := by linarith
  -- each share times its `u` or `v`
  have cap {N R : ℝ} (hN : n₀ ≤ N) (h : N * R ≤ P + V) : R ≤ ν + 0.2077 :=
    cap4 n₀0 L0 (by linarith) ν1 E0 Eb V1 (mul_le_of_le_one_right (hR.n0 p) (hr p).2) (hc.most p) hN h
  have PV : ∀ i ∈ bef, n i * (r i * u i) ≤ P + V := fun i hi => by
    have := Finset.single_le_sum tB hi; linarith
  have PV' : ∀ i ∈ aft, n i * (r i * u i) ≤ P + V := fun i hi => by
    have := Finset.single_le_sum tA hi; linarith
  have PV'' : ∀ i ∈ aft, m i * (ρ i * (t i * x i)) ≤ P + V := fun i hi => by
    have := Finset.single_le_sum tR hi; linarith
  -- Step 3: the second slope, row by row
  have k1 : 0.2077 * FB ≤ ∑ i ∈ bef, n i * (r i * ((1 - r i) * u i ^ 2 - (1 + u i) - t i ^ 2 * x i)) := by
    rw [hFB, Finset.mul_sum]
    refine Finset.sum_le_sum fun i hi => ?_
    rcases hc.n_or i with h0 | h0
    · rw [h0]; simp
    have R := cap h0 (PV i hi)
    obtain ⟨h1, h2, h3⟩ := B1 hi
    have key := before4 (hL.trans h1) ν1 xb h2 (show u i = -t i * (1 - x i) - 1 by simp only [hu]; ring) R
    rw [neg_sq] at key
    have := mul_le_mul_of_nonneg_left key (mul_nonneg (hR.n0 i) (hr i).1.le)
    linarith
  have k2 : 0.2077 * FA ≤ ∑ i ∈ aft, n i * (r i * ((1 - r i) * u i ^ 2 - (1 + u i) - t i ^ 2 * x i)) := by
    rw [hFA, Finset.mul_sum]
    refine Finset.sum_le_sum fun i hi => ?_
    rcases hc.n_or i with h0 | h0
    · rw [h0]; simp
    have R := cap h0 (PV' i hi)
    obtain ⟨h1, h2⟩ := A1 hi
    have key := after4 (hL.trans h1) ν1 h2 (show u i = t i * (x i - 1) - 1 from rfl) R
    have := mul_le_mul_of_nonneg_left key (mul_nonneg (hR.n0 i) (hr i).1.le)
    linarith
  have k3 : 0.2077 * RA ≤ ∑ i ∈ aft, m i * (ρ i * ((1 - ρ i) * (t i * x i) ^ 2 - (t i + t i ^ 2) * x i)) := by
    rw [hRA, Finset.mul_sum]
    refine Finset.sum_le_sum fun i hi => ?_
    rcases hc.m_or i with h0 | h0
    · rw [h0]; simp
    have R := cap h0 (PV'' i hi)
    obtain ⟨h1, h2⟩ := A1 hi
    have key := running4 (hL.trans h1) ν1 h2 R
    have := mul_le_mul_of_nonneg_left key (mul_nonneg (hR.m0 i) (hρ i).1.le)
    linarith
  have k4 : -(E * P) ≤ ∑ i ∈ bef, m i * (ρ i * ((1 - ρ i) * (t i * x i) ^ 2 - (t i + t i ^ 2) * x i)) := by
    refine (neg_le_neg W1).trans ?_
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_le_sum fun i hi => ?_
    have h1 := (B1 hi).1
    have key : -(t i ^ 2 * x i) ≤ (1 - ρ i) * (t i * x i) ^ 2 - (t i + t i ^ 2) * x i := by
      have a1 := mul_nonneg (show 0 ≤ 1 - ρ i by linarith [(hρ i).2]) (sq_nonneg (t i * x i))
      have a2 := mul_nonneg (show 0 ≤ -t i by linarith) (x0 i).le
      nlinarith
    have := mul_le_mul_of_nonneg_left key (mul_nonneg (hR.m0 i) (hρ i).1.le)
    linarith
  -- together
  unfold turn2 at s3
  rw [split, split (fun i => m i * _)] at s3
  have e1 : n p * (r p * ((1 - r p) * (1 + b * (y p - y p) * (1 - exp (zz a b (y p)))) ^ 2 + (b * (y p - y p) * (1 - exp (zz a b (y p))) - (b * (y p - y p)) ^ 2 * exp (zz a b (y p))))) = P * (1 - r p) := by
    simp only [sub_self, mul_zero, zero_mul, add_zero, one_pow, mul_one, zero_pow two_ne_zero, hP]; ring
  have e2 : m p * (ρ p * ((1 - ρ p) * (b * (y p - y p) * exp (zz a b (y p))) ^ 2 - (b * (y p - y p) + (b * (y p - y p)) ^ 2) * exp (zz a b (y p)))) = 0 := by simp
  have e3 (S : Finset ι) : ∑ i ∈ S, n i * (r i * ((1 - r i) * (1 + b * (y i - y p) * (1 - exp (zz a b (y i)))) ^ 2 + (b * (y i - y p) * (1 - exp (zz a b (y i))) - (b * (y i - y p)) ^ 2 * exp (zz a b (y i))))) =
      ∑ i ∈ S, n i * (r i * ((1 - r i) * u i ^ 2 - (1 + u i) - t i ^ 2 * x i)) := Finset.sum_congr rfl fun i _ => by simp only [hu, ht, hx]; ring
  rw [e1, e2, e3, e3] at s3
  have p1 : 0 ≤ P * (1 - r p) := mul_nonneg P0.le (by linarith [(hr p).2])
  have p2 := mul_lt_mul_of_pos_right Eb P0
  simp only [ht, hx] at k3 k4
  linarith

end steepest

/-- **Theorem 4** of mixture_highest_peak.rst. A mixture of any number of Weibulls, on failures and running units; `d` at most the gap between any two different ages. At a point that is a local maximum in the
`(a, b)` of each part, and so at every peak, every part has `b d < L`, for every `L ≥ ν + 3` with `e^L ≥ 8 (m / n₀) L²`. -/
theorem shapes_with_running {n₀ ν d L : ℝ} (hc : Counts y n m n₀ ν) (hn : ∀ i, 0 ≤ n i) (hm0 : ∀ i, 0 ≤ m i) (hW : ∀ k, 0 < W k) (hB : ∀ k, 0 < B k)
    (hpeak : ∀ k, IsLocalMax (fun p : ℝ × ℝ => mixLik y n m W (Function.update A k p.1) (Function.update B k p.2)) (A k, B k))
    (hd : ∀ i j, i ≠ j → d ≤ |y j - y i|) (hL : ν + 3 ≤ L) (hL2 : 8 * ((∑ i, m i) / n₀) * L ^ 2 ≤ exp L) (k : κ) : B k * d < L := by
  classical
  -- the steepest part
  obtain ⟨s, -, hs⟩ := Finset.univ.exists_max_image B ⟨k, Finset.mem_univ k⟩
  have hs (j : κ) : B j ≤ B s := hs j (Finset.mem_univ j)
  have n₀0 := hc.n₀_pos
  have ν1 : 1 ≤ ν := by
    obtain ⟨i, hi⟩ := hc.failure
    have h2 := ((hc.n_or i).resolve_left hi).trans (hc.most i)
    by_contra h; push Not at h
    have := mul_lt_mul_of_pos_right h n₀0
    linarith
  suffices h : B s * d < L by
    rcases le_or_gt d 0 with hd0 | hd0
    · have := mul_nonpos_of_nonneg_of_nonpos (hB k).le hd0; linarith
    · exact (mul_le_mul_of_nonneg_right (hs k) hd0.le).trans_lt h
  by_contra hcon
  push Not at hcon
  -- both conditions hold for `b d` too
  set Λ := B s * d with hΛ
  have cond : 8 * (∑ i, m i) * Λ ^ 2 ≤ n₀ * exp Λ := by
    have h1 := (falling (show 2 ≤ L by linarith) hcon).2
    have M0 : 0 ≤ ∑ i, m i := Finset.sum_nonneg fun i _ => hm0 i
    have h2 : 8 * (∑ i, m i) * L ^ 2 ≤ n₀ * exp L := by
      have := mul_le_mul_of_nonneg_left hL2 n₀0.le
      have e : n₀ * (8 * ((∑ i, m i) / n₀) * L ^ 2) = 8 * (∑ i, m i) * L ^ 2 := by field_simp
      rwa [e] at this
    have e1 : exp L * exp (-L) = 1 := by rw [← exp_add]; simp
    have e2 : exp Λ * exp (-Λ) = 1 := by rw [← exp_add]; simp
    have h3 := mul_le_mul_of_nonneg_right h2 (exp_pos (-L)).le
    have h4 : 8 * (∑ i, m i) * (Λ ^ 2 * exp (-Λ)) ≤ n₀ := by
      refine (mul_le_mul_of_nonneg_left h1 (by positivity)).trans ?_
      calc 8 * (∑ i, m i) * (L ^ 2 * exp (-L)) = 8 * (∑ i, m i) * L ^ 2 * exp (-L) := by ring
        _ ≤ n₀ * exp L * exp (-L) := h3
        _ = n₀ := by rw [mul_assoc, e1, mul_one]
    have h5 := mul_le_mul_of_nonneg_right h4 (exp_pos Λ).le
    have e : 8 * (∑ i, m i) * (Λ ^ 2 * exp (-Λ)) * exp Λ = 8 * (∑ i, m i) * Λ ^ 2 := by
      calc 8 * (∑ i, m i) * (Λ ^ 2 * exp (-Λ)) * exp Λ = 8 * (∑ i, m i) * Λ ^ 2 * (exp Λ * exp (-Λ)) := by ring
        _ = _ := by rw [e2, mul_one]
    rwa [e] at h5
  have hR : Rows n m (othF y W A B s) (othR y W A B s) := ⟨hn, hm0, fun i => Finset.sum_nonneg fun j _ => (mul_pos (hW j) (dens_pos (hB j) _ _)).le,
    fun i => Finset.sum_nonneg fun j _ => (mul_pos (hW j) (surv_pos _ _ _)).le⟩
  have hp := hpeak s
  simp only [mix_part] at hp
  refine steepest_limit hc hR (hW s) (hB s) hp (fun j p h => (shares_of_steepest hW hB s hs h).1) (fun j p h => (shares_of_steepest hW hB s hs h).2)
    (hL.trans hcon) cond fun i j hij => ?_
  rw [abs_mul, abs_of_pos (hB s)]
  exact mul_le_mul_of_nonneg_left (hd i j hij) (hB s).le

/-- "For example `L = max (ν + 3) (6 + 1.25 log⁺ (m / n₀))`." -/
theorem example_limit {q ν : ℝ} (hq : 0 ≤ q) : let L := max (ν + 3) (6 + 1.25 * max 0 (log q)); ν + 3 ≤ L ∧ 8 * q * L ^ 2 ≤ exp L := by
  intro L
  set X := max 0 (log q) with hX
  have X0 : 0 ≤ X := le_max_left _ _
  have hL : 6 + 1.25 * X ≤ L := le_max_right _ _
  refine ⟨le_max_left _ _, ?_⟩
  have L0 : 0 < L := by linarith
  have qX : q ≤ exp X := by
    rcases hq.eq_or_lt with h | h
    · rw [← h]; exact (exp_pos _).le
    · exact (exp_log h).symm.trans_le (exp_le_exp.mpr (le_max_right _ _))
  -- `log L ≤ log 10 + L / 10 - 1`
  have l10 : log 10 ≤ 2.303 := by
    rw [log_le_iff_le_exp (by norm_num)]
    have h := exp_ge (show (0 : ℝ) ≤ 2.303 by norm_num); norm_num at h ⊢; linarith
  have lL : log L ≤ log 10 + L / 10 - 1 := by
    have := log_le_sub_one_of_pos (show 0 < L / 10 by positivity)
    rw [log_div L0.ne' (by norm_num)] at this; linarith
  have l8 : log 8 ≤ 2.0795 := by
    have : log 8 = 3 * log 2 := by rw [show (8 : ℝ) = 2 ^ 3 by norm_num, log_pow]; norm_num
    rw [this]; linarith [log_two_lt_d9]
  have key : log 8 + X + 2 * log L ≤ L := by linarith
  calc 8 * q * L ^ 2 ≤ 8 * exp X * L ^ 2 := by gcongr
    _ = exp (log 8 + X + 2 * log L) := by rw [exp_add, exp_add, exp_log (by norm_num), two_mul, exp_add, exp_log L0]; ring
    _ ≤ exp L := exp_le_exp.mpr key

/-- **The other edges with running units** of mixture_highest_peak.rst: at a peak every part has `b (y_last - y₁) > 1` and `a > y₁`; `y₁` is the first age of a failure and there are failures at two ages; `y_last` is the
last age of all. The other parts can be any laws. -/
theorem edges_with_running {o o' : ι → ℝ} {w a b y₁ yl : ℝ} (hR : Rows n m o o') (hw : 0 < w) (hb : 0 < b) (hm : IsLocalMax (partLik y n m o o' w) (a, b))
    (h1 : ∀ i, 0 < n i → y₁ ≤ y i) (hl : ∀ i, y i ≤ yl) (htwo : ∃ i j, 0 < n i ∧ 0 < n j ∧ y i < y j) : 1 < b * (yl - y₁) ∧ y₁ < a := by
  obtain ⟨s1, s2⟩ := peak_slopes hR hw hb hm
  set r := shareF y o w a b
  set ρ := shareR y o' w a b
  set x := fun i => exp (zz a b (y i)) with hx
  have x0 (i : ι) : 0 < x i := exp_pos _
  have hr (i : ι) : 0 < r i := (share_mem (mul_pos hw (dens_pos hb a (y i))) (hR.o0 i)).1
  have hρ (i : ι) : 0 < ρ i := (share_mem (mul_pos hw (surv_pos a b (y i))) (hR.o0' i)).1
  obtain ⟨i, j, hi, hj, hij⟩ := htwo
  have mz (i j : ι) (h : y i < y j) : zz a b (y i) < zz a b (y j) := mul_lt_mul_of_pos_left (by linarith) hb
  constructor
  · -- `E z` over all rows with the weights `x` is 1 more than over the failures
    have s := (s2 a).1
    unfold turn1 at s
    set F := ∑ i, n i * r i with hF
    have F0 : 0 < F := Finset.sum_pos' (fun i _ => mul_nonneg (hR.n0 i) (hr i).le) ⟨i, Finset.mem_univ i, mul_pos hi (hr i)⟩
    have low : F * (b * (y₁ - a)) < ∑ i, n i * r i * zz a b (y i) := by
      rw [hF, Finset.sum_mul]
      refine Finset.sum_lt_sum (fun k _ => ?_) ⟨j, Finset.mem_univ j, ?_⟩
      · rcases (hR.n0 k).eq_or_lt with h | h
        · rw [← h]; simp
        · exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (by linarith [h1 k h]) hb.le) (mul_nonneg h.le (hr k).le)
      · exact mul_lt_mul_of_pos_left (mul_lt_mul_of_pos_left (by linarith [h1 i hi]) hb) (mul_pos hj (hr j))
    have tot : ∑ i, (n i * r i * x i + m i * ρ i * x i) = F := by
      rw [Finset.sum_add_distrib, hF]
      have e1 : ∑ i, n i * (r i * (1 - exp (zz a b (y i)))) = ∑ i, n i * r i - ∑ i, n i * r i * x i := by rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
      have e2 : ∑ i, m i * (ρ i * exp (zz a b (y i))) = ∑ i, m i * ρ i * x i := Finset.sum_congr rfl fun i _ => by ring
      rw [e1, e2] at s1; linarith
    have up : ∑ i, (n i * r i * x i + m i * ρ i * x i) * zz a b (y i) ≤ F * (b * (yl - a)) := by
      rw [← tot, Finset.sum_mul]
      exact Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (by linarith [hl k]) hb.le)
        (add_nonneg (mul_nonneg (mul_nonneg (hR.n0 k) (hr k).le) (x0 k).le) (mul_nonneg (mul_nonneg (hR.m0 k) (hρ k).le) (x0 k).le))
    have eq : F + ∑ i, n i * r i * zz a b (y i) = ∑ i, (n i * r i * x i + m i * ρ i * x i) * zz a b (y i) := by
      rw [hF, ← Finset.sum_add_distrib]
      rw [← Finset.sum_add_distrib] at s
      rw [← sub_eq_zero, ← Finset.sum_sub_distrib]
      refine Eq.trans (Finset.sum_congr rfl fun i _ => ?_) s
      simp only [hx, zz]; ring
    have : F * 1 < F * (b * (yl - y₁)) := by nlinarith
    exact lt_of_mul_lt_mul_left this F0.le
  · by_contra hcon
    push Not at hcon
    have pos (k : ι) (hk : 0 < n k) : 1 ≤ x k := one_le_exp_iff.mpr (mul_nonneg hb.le (by linarith [h1 k hk]))
    have pj : 1 < x j := one_lt_exp_iff.mpr (lt_of_le_of_lt (mul_nonneg hb.le (by linarith [h1 i hi])) (mz i j hij))
    have a1 : ∑ i, n i * (r i * (1 - x i)) < 0 := by
      refine Finset.sum_neg' (fun k _ => ?_) ⟨j, Finset.mem_univ j, mul_neg_of_pos_of_neg hj (mul_neg_of_pos_of_neg (hr j) (by linarith))⟩
      rcases (hR.n0 k).eq_or_lt with h | h
      · rw [← h]; simp
      · exact mul_nonpos_of_nonneg_of_nonpos h.le (mul_nonpos_of_nonneg_of_nonpos (hr k).le (by linarith [pos k h]))
    have a2 : 0 ≤ ∑ i, m i * (ρ i * x i) := Finset.sum_nonneg fun i _ => mul_nonneg (hR.m0 i) (mul_pos (hρ i) (x0 i)).le
    linarith

end Surpyval.MixtureHighestPeakRunning

#print axioms Surpyval.MixtureHighestPeakRunning.shares_of_steepest
#print axioms Surpyval.MixtureHighestPeakRunning.shapes_with_running
#print axioms Surpyval.MixtureHighestPeakRunning.example_limit
#print axioms Surpyval.MixtureHighestPeakRunning.edges_with_running
