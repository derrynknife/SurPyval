import SurpyvalProofs.FrailtyEnd
import SurpyvalProofs.FrailtyDerivative

/-!
# Shared frailty: the positive stable law

Lemma 1, Theorem 2 and Theorem 3 of `docs/proofs/frailty.rst` for the positive stable frailty. Such a
law is known by `E[exp (-(s u))] = exp (-s ^ α)`, `α = 1 - θ`, and nothing else of it is used.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyNone Surpyval.FrailtyTails Surpyval.FrailtyExists
  Surpyval.FrailtyDerivative Surpyval.FrailtyEnd

namespace Surpyval.FrailtyStable

open Polynomial in
/-- The polynomial with the coefficients `c_{D, j}` of the page. -/
noncomputable def P (α : ℝ) : ℕ → Polynomial ℝ
  | 0 => 1
  | D + 1 => C α * (X * P α D) + C (D : ℝ) * P α D - C α * (X * derivative (P α D))

lemma coeff_zero (α : ℝ) (D : ℕ) : (P α (D + 1)).coeff 0 = 0 := by
  induction D with
  | zero => simp [P]
  | succ D ih =>
    rw [P]
    simp only [Polynomial.coeff_sub, Polynomial.coeff_add, Polynomial.coeff_C_mul,
      Polynomial.coeff_X_mul_zero, ih]
    simp

/-- `c_{d+1, j+1} = α c_{d, j} + (d - (j + 1) α) c_{d, j+1}`, as on the page. -/
lemma coeff_succ (α : ℝ) (D j : ℕ) : (P α (D + 1)).coeff (j + 1) =
    α * (P α D).coeff j + (D - (j + 1) * α) * (P α D).coeff (j + 1) := by
  rw [P]
  simp only [Polynomial.coeff_sub, Polynomial.coeff_add, Polynomial.coeff_C_mul,
    Polynomial.coeff_X_mul, Polynomial.coeff_derivative]
  ring

lemma coeff_big (α : ℝ) (D j : ℕ) (h : D < j) : (P α D).coeff j = 0 := by
  induction D generalizing j with
  | zero => rw [P, Polynomial.coeff_one, ite_eq_right (by omega)]
  | succ D ih =>
    obtain ⟨i, rfl⟩ : ∃ i, j = i + 1 := ⟨j - 1, by omega⟩
    rw [coeff_succ, ih i (by omega), ih (i + 1) (by omega)]; ring

lemma eval_P (α : ℝ) (D : ℕ) (s : ℝ) :
    (P α D).eval s = ∑ j ∈ Finset.range (D + 1), (P α D).coeff j * s ^ j :=
  Polynomial.eval_eq_sum_range' (Nat.lt_succ_iff.mpr (Polynomial.natDegree_le_iff_coeff_eq_zero.mpr
    fun j hj => coeff_big α D j hj)) s

lemma coeff_continuous (D j : ℕ) : Continuous fun α : ℝ => (P α D).coeff j := by
  induction D generalizing j with
  | zero => exact continuous_const
  | succ D ih =>
    cases j with
    | zero => simp only [coeff_zero]; exact continuous_const
    | succ j =>
      simp only [coeff_succ]
      have h1 := ih j
      have h2 := ih (j + 1)
      fun_prop

lemma coeff_nonneg {α : ℝ} (h0 : 0 ≤ α) (h1 : α ≤ 1) (D j : ℕ) : 0 ≤ (P α D).coeff j := by
  induction D generalizing j with
  | zero => rw [P, Polynomial.coeff_one]; split_ifs <;> norm_num
  | succ D ih =>
    cases j with
    | zero => rw [coeff_zero]
    | succ j =>
      rw [coeff_succ]
      rcases le_or_gt (j + 1) D with h | h
      · have : ((j : ℝ) + 1) * α ≤ D := by
          have : ((j + 1 : ℕ) : ℝ) ≤ D := by exact_mod_cast h
          push_cast at this
          nlinarith [(Nat.cast_nonneg j : (0 : ℝ) ≤ j)]
        have := ih j
        have := ih (j + 1)
        have : 0 ≤ (D : ℝ) - (j + 1) * α := by linarith
        positivity
      · rw [coeff_big α D (j + 1) h, mul_zero, add_zero]
        exact mul_nonneg h0 (ih j)

/-- `c_{D, j} ≤ α D!`. -/
lemma coeff_le {α : ℝ} (h0 : 0 ≤ α) (h1 : α ≤ 1) (D j : ℕ) :
    (P α (D + 1)).coeff j ≤ α * (D + 1).factorial := by
  induction D generalizing j with
  | zero =>
    cases j with
    | zero => rw [coeff_zero]; positivity
    | succ j =>
      rw [coeff_succ]
      cases j with
      | zero => simp [P, Polynomial.coeff_one]
      | succ j => simp [P, Polynomial.coeff_one]; exact h0
  | succ D ih =>
    cases j with
    | zero => rw [coeff_zero]; positivity
    | succ j =>
      rw [coeff_succ, Nat.factorial_succ (D + 1)]
      have a := ih j
      have b := ih (j + 1)
      have c := coeff_nonneg h0 h1 (D + 1) (j + 1)
      have e := coeff_nonneg h0 h1 (D + 1) j
      have : 0 ≤ ((j : ℝ) + 1) * α * (P α (D + 1)).coeff (j + 1) := by positivity
      have h2 : ((D + 1 : ℕ) : ℝ) * (P α (D + 1)).coeff (j + 1) ≤
          ((D + 1 : ℕ) : ℝ) * (α * (D + 1).factorial) := by gcongr
      have h3 : α * (P α (D + 1)).coeff j ≤ 1 * (α * (D + 1).factorial) := by gcongr
      push_cast at *
      nlinarith

/-- What a group adds with a positive stable frailty. -/
theorem mass_stable {α : ℝ} {μ : Measure ℝ} (hμ : IsPositiveStable α μ) (D : ℕ) {H : ℝ}
    (hH : 0 < H) : mass μ D H = exp (-H ^ α) * (H ^ D)⁻¹ * (P α D).eval (H ^ α) := by
  induction D generalizing H with
  | zero => simpa [mass, P] using hμ.laplace H hH.le
  | succ D ih =>
    have h1 := mass_hasDerivAt hμ.toIsFrailty D hH
    have hs : HasDerivAt (fun x : ℝ => x ^ α) (α * H ^ α / H) H := by
      refine (hasDerivAt_rpow_const (Or.inl hH.ne')).congr_deriv ?_
      rw [rpow_sub_one hH.ne']; ring
    have hp : HasDerivAt (fun x : ℝ => (x ^ D)⁻¹) (-(D / H) * (H ^ D)⁻¹) H := by
      refine ((hasDerivAt_id' H).fun_pow D |>.fun_inv (by positivity)).congr_deriv ?_
      cases D with
      | zero => simp
      | succ n => simp only [Nat.add_sub_cancel]; field_simp; ring
    have hq : HasDerivAt (fun x : ℝ => (P α D).eval (x ^ α))
        ((Polynomial.derivative (P α D)).eval (H ^ α) * (α * H ^ α / H)) H :=
      HasDerivAt.comp (h₂ := fun y => (P α D).eval y) (h := fun x : ℝ => x ^ α) H
        ((P α D).hasDerivAt (H ^ α)) hs
    have h2 := (hs.neg.exp.mul hp).mul hq
    have h3 : HasDerivAt (mass μ D) _ H := h2.congr_of_eventuallyEq (by
      filter_upwards [Ioi_mem_nhds hH] with x hx
      exact ih hx)
    have h4 := h1.unique h3
    rw [neg_eq_iff_eq_neg] at h4
    rw [h4]
    simp only [Pi.mul_apply, Pi.neg_apply, P, Polynomial.eval_add, Polynomial.eval_mul,
      Polynomial.eval_sub, Polynomial.eval_X, Polynomial.eval_C]
    field_simp
    ring

/-- The bound on `exp χ` that both Lemma 1 and Theorem 3 use. -/
lemma exp_chi_le {α : ℝ} (h0 : 0 ≤ α) (h1 : α ≤ 1) {μ : Measure ℝ} (hμ : IsPositiveStable α μ) {D : ℕ}
    (hD : 1 ≤ D) {H : ℝ} (hH : 0 < H) :
    exp (chi μ D H) ≤ α * (D.factorial * ((D + 1) * (D + 1).factorial)) * exp (-(α * |log H|)) := by
  have hs : 0 < H ^ α := rpow_pos_of_pos hH α
  obtain ⟨n, rfl⟩ : ∃ n, D = n + 1 := ⟨D - 1, by omega⟩
  have e : exp (chi μ (n + 1) H) = exp (-H ^ α) * (P α (n + 1)).eval (H ^ α) := by
    rw [chi, psi, exp_add, exp_log (hμ.mass_pos _ hH), ← log_pow, exp_log (by positivity),
      mass_stable hμ _ hH]
    field_simp
  have t : ∀ j ∈ Finset.range (n + 1 + 1), (P α (n + 1)).coeff j * (H ^ α) ^ j * exp (-H ^ α) ≤
      α * (n + 1).factorial * ((n + 1 + 1).factorial * exp (-(α * |log H|))) := by
    intro j hj
    have hj : j ≤ n + 1 := by simpa [Nat.lt_succ_iff] using hj
    cases j with
    | zero => rw [coeff_zero]; simp only [zero_mul]; positivity
    | succ j =>
      have a := coeff_le h0 h1 n (j + 1)
      have a0 := coeff_nonneg h0 h1 (n + 1) (j + 1)
      have f : ((j + 1 + 1).factorial : ℝ) ≤ (n + 1 + 1).factorial := by
        exact_mod_cast Nat.factorial_le (by omega)
      have l : H ^ α = exp (α * log H) := by rw [rpow_def_of_pos hH, mul_comm]
      have b : (H ^ α) ^ (j + 1) * exp (-H ^ α) ≤ (n + 1 + 1).factorial * exp (-(α * |log H|)) := by
        rcases abs_cases (log H) with ⟨h, -⟩ | ⟨h, -⟩ <;> rw [h]
        · refine (pow_exp_le_down one_pos le_rfl hs (j + 1)).trans ?_
          rw [rpow_neg_one, exp_neg (α * log H), ← l]
          gcongr
        · refine (pow_exp_le_up one_pos le_rfl hs (Nat.le_add_left 1 j)).trans ?_
          rw [rpow_one, mul_neg, neg_neg, ← l]
          gcongr
      rw [mul_assoc]
      gcongr
  rw [e, eval_P, mul_comm, Finset.sum_mul]
  refine (Finset.sum_le_sum t).trans_eq ?_
  rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  push_cast; ring

/-- **Lemma 1** of `frailty.rst` for the positive stable, over `α₀ ≤ α ≤ 1`. -/
theorem stable_tails {α₀ : ℝ} (hα₀ : 0 < α₀) (N : ℕ) :
    ∃ C, ∀ α ∈ Icc α₀ 1, ∀ μ, IsPositiveStable α μ → Tails μ N C α₀ := by
  set K : ℝ := N.factorial * ((N + 1) * (N + 1).factorial) with hK
  have hf (n : ℕ) : (1 : ℝ) ≤ n.factorial := by exact_mod_cast Nat.one_le_iff_ne_zero.mpr n.factorial_ne_zero
  have hK1 : 1 ≤ K := by
    have := hf N
    have := hf (N + 1)
    have : (1 : ℝ) ≤ N + 1 := by linarith [(Nat.cast_nonneg N : (0 : ℝ) ≤ N)]
    have : 1 ≤ ((N : ℝ) + 1) * (N + 1).factorial := by nlinarith
    rw [hK]; nlinarith
  refine ⟨log K, fun α hα μ hμ => ⟨fun D hD hN H hH => ?_, fun H hH => ?_⟩⟩
  · have h0 : 0 ≤ α := hα₀.le.trans hα.1
    have h := exp_chi_le h0 hα.2 hμ hD hH
    rw [← exp_le_exp, sub_eq_add_neg, exp_add, exp_log (by linarith)]
    refine h.trans ?_
    have h1 : (D.factorial : ℝ) ≤ N.factorial := by exact_mod_cast Nat.factorial_le hN
    have h2 : ((D + 1).factorial : ℝ) ≤ (N + 1).factorial := by exact_mod_cast Nat.factorial_le (by omega)
    have h3 : (D : ℝ) ≤ N := by exact_mod_cast hN
    have h4 : exp (-(α * |log H|)) ≤ exp (-(α₀ * |log H|)) :=
      exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_right hα.1 (abs_nonneg _)))
    have h5 : α * (D.factorial * ((D + 1) * (D + 1).factorial)) ≤ 1 * K := by
      rw [hK]; have := hα.2; gcongr
    rw [one_mul] at h5
    gcongr
  · have h0 : 0 ≤ α := hα₀.le.trans hα.1
    have e : chi μ 0 H = -H ^ α := by
      rw [chi, psi, mass_stable hμ 0 hH]; simp [P]
    rw [e]
    have hs : 0 < H ^ α := rpow_pos_of_pos hH α
    have hl := log_nonneg hK1
    rcases max_cases (log H) 0 with ⟨h, hh⟩ | ⟨h, -⟩ <;> rw [h]
    · have := log_le_sub_one_of_pos hs
      rw [log_rpow hH] at this
      nlinarith [hα.1]
    · linarith

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  (d : Data κ ι γ F)

/-- **Theorem 2** of `frailty.rst` for the positive stable: if no direction separates, there is a best
answer over all parameters and each compact set of `θ` in `[0, 1)`: each range `[0, 1 - α₀]`, and each
one `θ`. -/
theorem stable_best_bounded (hs : d.Spans) (hn : ∀ v, ¬ d.Separates v) {law : ℝ → Measure ℝ}
    (hl : ∀ θ ∈ Ico (0 : ℝ) 1, IsPositiveStable (1 - θ) (law θ)) {T : Type*} [TopologicalSpace T]
    {K : Set T} (hK : IsCompact K) (hK0 : K.Nonempty) {θ : T → ℝ} (hθ : ContinuousOn θ K)
    (hKp : ∀ t ∈ K, θ t ∈ Ico (0 : ℝ) 1) :
    ∃ φ ∈ d.range, ∃ t ∈ K, ∀ φ' ∈ d.range, ∀ t' ∈ K,
      d.logLik φ' (law (θ t')) ≤ d.logLik φ (law (θ t)) := by
  obtain ⟨t₁, ht₁, hmax⟩ := hK.exists_isMaxOn hK0 hθ
  have hα₀ : 0 < 1 - θ t₁ := by linarith [(hKp t₁ ht₁).2]
  obtain ⟨C, hC⟩ := stable_tails hα₀ (Fintype.card F)
  refine frailty_exists_best (law := fun t => law (θ t)) d hs hn hK hK0
    (fun t ht => (hl _ (hKp t ht)).toIsFrailty) hα₀
    (fun t ht => hC (1 - θ t) ⟨by linarith [isMaxOn_iff.mp hmax t ht], by linarith [(hKp t ht).1]⟩ _
      (hl _ (hKp t ht))) fun D H hH => ?_
  have c1 : ContinuousOn (fun t => H ^ (1 - θ t)) K :=
    ContinuousOn.rpow continuousOn_const (continuousOn_const.sub hθ) fun t _ => Or.inl hH.ne'
  have c2 : ContinuousOn (fun t => ∑ j ∈ Finset.range (D + 1),
      (P (1 - θ t) D).coeff j * (H ^ (1 - θ t)) ^ j) K :=
    continuousOn_finsetSum _ fun j _ =>
      ((coeff_continuous D j).comp_continuousOn (continuousOn_const.sub hθ)).mul (c1.pow j)
  refine ((c1.neg.rexp.mul (continuousOn_const (c := (H ^ D)⁻¹))).mul c2).congr fun t ht => ?_
  rw [mass_stable (hl _ (hKp t ht)) D hH, eval_P]; rfl

lemma theta_continuousOn (Θ : ℝ) : ContinuousOn (fun t : ℝ => 1 - 1 / (1 + t)) (Icc 0 Θ) := by
  have h : ContinuousOn (fun t : ℝ => 1 / (1 + t)) (Icc 0 Θ) := by
    refine ContinuousOn.div continuousOn_const (continuous_const.add continuous_id).continuousOn ?_
    intro t ht
    have : (0 : ℝ) ≤ t := ht.1
    show 1 + t ≠ 0
    positivity
  exact continuousOn_const.sub h

lemma log_div_falls {K : ℝ} (hK : 0 < K) : Tendsto (fun t : ℝ => log (K / (1 + t))) atTop atBot := by
  have h1 : Tendsto (fun t : ℝ => 1 + t) atTop atTop := tendsto_atTop_add_const_left _ 1 tendsto_id
  have h2 : Tendsto (fun t : ℝ => K / (1 + t)) atTop (𝓝 0) := h1.const_div_atTop K
  refine tendsto_log_nhdsNE_zero.comp (tendsto_nhdsWithin_iff.mpr ⟨h2, ?_⟩)
  filter_upwards [eventually_ge_atTop 0] with t ht
  have : 0 < K / (1 + t) := by positivity
  exact this.ne'

/-- **Theorem 3** of `frailty.rst` for the positive stable. If no direction separates and none is
gathering, there is a best answer over all parameters and all `θ` in `[0, 1)`. -/
theorem stable_best [Nonempty F] (hs : d.Spans) (hn : ∀ v, ¬ d.Separates v) (hg : ∀ v, ¬ d.Gathers v)
    {law : ℝ → Measure ℝ} (hl : ∀ θ ∈ Ico (0 : ℝ) 1, IsPositiveStable (1 - θ) (law θ)) :
    ∃ φ ∈ d.range, ∃ θ ∈ Ico (0 : ℝ) 1, ∀ φ' ∈ d.range, ∀ θ' ∈ Ico (0 : ℝ) 1,
      d.logLik φ' (law θ') ≤ d.logLik φ (law θ) := by
  -- `θ = 1 - 1 / (1 + t)`, with `t` from 0 on
  set θ : ℝ → ℝ := fun t => 1 - 1 / (1 + t) with hθ
  have h1 : ∀ t, 0 ≤ t → θ t ∈ Ico (0 : ℝ) 1 := fun t ht => by
    have a : 0 < 1 / (1 + t) := by positivity
    have b : 1 / (1 + t) ≤ 1 := by rw [div_le_one (by linarith)]; linarith
    exact ⟨by simp only [hθ]; linarith, by simp only [hθ]; linarith⟩
  have e : ∀ t, 1 - θ t = 1 / (1 + t) := fun t => by simp [hθ]
  have hb0 : ∀ Θ, 0 ≤ Θ → ∃ φ ∈ d.range, ∃ t ∈ Icc 0 Θ, ∀ φ' ∈ d.range, ∀ t' ∈ Icc 0 Θ,
      d.logLik φ' (law (θ t')) ≤ d.logLik φ (law (θ t)) := fun Θ hΘ =>
    stable_best_bounded d hs hn hl isCompact_Icc ⟨0, le_rfl, hΘ⟩ (theta_continuousOn Θ)
      fun t ht => h1 t ht.1
  obtain ⟨φ, hφ, t, ht, hb⟩ := best_of_falls (law := fun t => law (θ t)) d hb0
    (logLik_falls d hg (fun t ht => (hl _ (h1 t ht)).toIsFrailty) (by
      intro D hD
      obtain ⟨K, hK⟩ : ∃ K : ℝ, K = D.factorial * ((D + 1) * (D + 1).factorial) := ⟨_, rfl⟩
      have hK0 : 0 < K := by rw [hK]; positivity
      refine ⟨fun t => log (K / (1 + t)), log_div_falls hK0, ?_⟩
      · filter_upwards [eventually_ge_atTop 0] with t ht H hH
        have hα : 0 < 1 - θ t := by rw [e]; positivity
        have h := exp_chi_le hα.le (by linarith [(h1 t ht).1]) (hl _ (h1 t ht)) hD hH
        rw [← hK] at h
        rw [← exp_le_exp, exp_log (by positivity)]
        refine h.trans ?_
        have : exp (-((1 - θ t) * |log H|)) ≤ 1 := exp_le_one_iff.mpr (by
          have : 0 ≤ (1 - θ t) * |log H| := by positivity
          linarith)
        calc _ ≤ (1 - θ t) * K * 1 := by gcongr
          _ = _ := by rw [e]; ring))
  refine ⟨φ, hφ, θ t, h1 t ht, fun φ' hφ' θ' hθ' => ?_⟩
  have h2 : 0 < 1 - θ' := by linarith [hθ'.2]
  have h3 : 0 ≤ 1 / (1 - θ') - 1 := by
    rw [sub_nonneg, le_div_iff₀ h2]; linarith [hθ'.1]
  have := hb φ' hφ' (1 / (1 - θ') - 1) h3
  have h4 : θ (1 / (1 - θ') - 1) = θ' := by simp [hθ]
  simpa only [h4] using this

#print axioms stable_tails
#print axioms stable_best_bounded
#print axioms stable_best

end Surpyval.FrailtyStable
