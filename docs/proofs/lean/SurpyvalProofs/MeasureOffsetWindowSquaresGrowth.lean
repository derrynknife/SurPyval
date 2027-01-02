import SurpyvalProofs.MeasureOffsetWindowSquaresBends

/-!
# A Weibull with an offset fitted by least squares to units seen through windows: what rises and what falls

Theorem 46, part 2, of `docs/proofs/other_measures.rst` (section "An offset, and units seen through windows").

* That `N`, `N'` and `N''` have the sign of `u - v` and grow in size with `s` is `line_grows`. `start_grows`: for a start at `z > y` `M`, `M'`, `M' / M` and `M'' / M` are above 0 and rise.
* `psi_falls`, `psi1_rises`: `ψ` falls from 1 to 0, and `ψ'` rises from `-1/2` to 0.
* `by_way` and `by_rate`: how `M κ'(λ M)` and `M² κ''(λ M)` go with `M` and with `λ`.
* `factors_over_a_cell`: so each of the factors of part 1 lies between two numbers that the ends of `λ` and `s` give; `factors_to_a_start`: and where `s₁ u(a) = 1` between one such number and a limit, which can
  be infinite.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MeasureOffsetWindowSquares

open MeasureOffsetSquares (N N1 N2 N_slope N1_slope N_rises N_falls N_same N1_same N2_same proper_inside power_slope power_rises Proper)
open MeasureWindowKappa

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-- **Theorem 46, part 2, its first words.** `N(v, u)`, `N'` and `N''` have the sign of `u - v`, and grow in size as `s` rises. -/
theorem line_grows {v u s r : ℝ} (hv : 0 ≤ v) (hu : 0 ≤ u) (hsr : s < r) (h1 : r * v < 1) (h2 : r * u < 1) :
    (v < u → (0 < N v u s ∧ N v u s < N v u r) ∧ (0 < N1 v u s ∧ N1 v u s < N1 v u r) ∧ 0 < N2 v u s ∧ N2 v u s < N2 v u r) ∧
    (u < v → (N v u s < 0 ∧ N v u r < N v u s) ∧ (N1 v u s < 0 ∧ N1 v u r < N1 v u s) ∧ N2 v u s < 0 ∧ N2 v u r < N2 v u s) ∧
    (u = v → N v u s = 0 ∧ N1 v u s = 0 ∧ N2 v u s = 0) :=
  ⟨fun h => N_rises hv h hsr h2, fun h => N_falls hu h hsr h1, fun h => by rw [h]; exact ⟨N_same, N1_same, N2_same⟩⟩

/-! ## The way to a start -/

/-- `μ j = ∫ t ^ j / (1 - s t) ^ (j + 1) dt`. -/
noncomputable def mu (j : ℕ) (y z s : ℝ) : ℝ := ∫ t in y..z, t ^ j / (1 - s * t) ^ (j + 1)

section Start

variable {y z s r : ℝ}

lemma N_mu : N y z s = mu 0 y z s := by simp [N, mu]
lemma N1_mu : N1 y z s = mu 1 y z s := by simp [N1, mu]
lemma N2_mu : N2 y z s = 2 * mu 2 y z s := by rw [N2, mu, ← intervalIntegral.integral_const_mul]; congr 1; ext t; ring

lemma mu_slope (j : ℕ) (hy : s * y < 1) (hz : s * z < 1) : HasDerivAt (fun r => mu j y z r) ((j + 1) * mu (j + 1) y z s) s := by
  refine (power_slope j ⟨hy, hz⟩).congr_deriv ?_
  rw [mu, ← intervalIntegral.integral_const_mul]; congr 1; ext t; ring

lemma mu_pos (j : ℕ) (y0 : 0 ≤ y) (h : y < z) (hz : s * z < 1) : 0 < mu j y z s := (power_rises j y0 h hz hz).1

lemma mu_integrable (j : ℕ) (hy : s * y < 1) (hz : s * z < 1) : IntervalIntegrable (fun t => t ^ j / (1 - s * t) ^ (j + 1)) volume y z :=
  (ContinuousOn.div (by fun_prop) (by fun_prop) fun t ht => (pow_pos (proper_inside hy hz ht) _).ne').intervalIntegrable

/-- `μ1² ≤ μ0 μ2` and `μ1 μ2 ≤ μ0 μ3`: with `R = t / (1 - s t)` and its mean `m = μ1 / μ0`, `(R - m)²` and `(R - m)² (R + m)` are not below 0. -/
lemma mu_products (y0 : 0 ≤ y) (h : y < z) (hy : s * y < 1) (hz : s * z < 1) : mu 1 y z s ^ 2 ≤ mu 0 y z s * mu 2 y z s ∧ mu 1 y z s * mu 2 y z s ≤ mu 0 y z s * mu 3 y z s := by
  have p0 := mu_pos 0 y0 h hz
  have p1 := mu_pos 1 y0 h hz
  set m := mu 1 y z s / mu 0 y z s with hm
  have m0 : 0 < m := div_pos p1 p0
  have e : m * mu 0 y z s = mu 1 y z s := div_mul_cancel₀ _ p0.ne'
  have i := fun j => mu_integrable j hy hz
  have pos : ∀ t ∈ Icc y z, 0 < 1 - s * t ∧ 0 ≤ t := fun t ht => ⟨proper_inside hy hz (by rwa [uIcc_of_le h.le]), y0.trans ht.1⟩
  have a : 0 ≤ mu 2 y z s - 2 * m * mu 1 y z s + m ^ 2 * mu 0 y z s := by
    have : mu 2 y z s - 2 * m * mu 1 y z s + m ^ 2 * mu 0 y z s =
        ∫ t in y..z, t ^ 2 / (1 - s * t) ^ (2 + 1) - 2 * m * (t ^ 1 / (1 - s * t) ^ (1 + 1)) + m ^ 2 * (t ^ 0 / (1 - s * t) ^ (0 + 1)) := by
      rw [intervalIntegral.integral_add ((i 2).sub ((i 1).const_mul _)) ((i 0).const_mul _), intervalIntegral.integral_sub (i 2) ((i 1).const_mul _), intervalIntegral.integral_const_mul,
        intervalIntegral.integral_const_mul]; rfl
    rw [this]
    refine intervalIntegral.integral_nonneg h.le fun t ht => ?_
    obtain ⟨q, -⟩ := pos t ht
    have q' := q.ne'
    have : t ^ 2 / (1 - s * t) ^ (2 + 1) - 2 * m * (t ^ 1 / (1 - s * t) ^ (1 + 1)) + m ^ 2 * (t ^ 0 / (1 - s * t) ^ (0 + 1)) = (t / (1 - s * t) - m) ^ 2 / (1 - s * t) := by
      generalize 1 - s * t = d at q'; field_simp; ring
    rw [this]; positivity
  have b : 0 ≤ mu 3 y z s - m * mu 2 y z s - m ^ 2 * mu 1 y z s + m ^ 3 * mu 0 y z s := by
    have : mu 3 y z s - m * mu 2 y z s - m ^ 2 * mu 1 y z s + m ^ 3 * mu 0 y z s =
        ∫ t in y..z, t ^ 3 / (1 - s * t) ^ (3 + 1) - m * (t ^ 2 / (1 - s * t) ^ (2 + 1)) - m ^ 2 * (t ^ 1 / (1 - s * t) ^ (1 + 1)) + m ^ 3 * (t ^ 0 / (1 - s * t) ^ (0 + 1)) := by
      rw [intervalIntegral.integral_add (((i 3).sub ((i 2).const_mul _)).sub ((i 1).const_mul _)) ((i 0).const_mul _),
        intervalIntegral.integral_sub ((i 3).sub ((i 2).const_mul _)) ((i 1).const_mul _), intervalIntegral.integral_sub (i 3) ((i 2).const_mul _), intervalIntegral.integral_const_mul,
        intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul]; rfl
    rw [this]
    refine intervalIntegral.integral_nonneg h.le fun t ht => ?_
    obtain ⟨q, t0⟩ := pos t ht
    have q' := q.ne'
    have : t ^ 3 / (1 - s * t) ^ (3 + 1) - m * (t ^ 2 / (1 - s * t) ^ (2 + 1)) - m ^ 2 * (t ^ 1 / (1 - s * t) ^ (1 + 1)) + m ^ 3 * (t ^ 0 / (1 - s * t) ^ (0 + 1)) =
        (t / (1 - s * t) - m) ^ 2 * (t / (1 - s * t) + m) / (1 - s * t) := by
      generalize 1 - s * t = d at q'; field_simp; ring
    rw [this]; positivity
  constructor
  · have : mu 1 y z s ^ 2 = m * mu 1 y z s * mu 0 y z s := by rw [← e]; ring
    have : 0 ≤ (mu 2 y z s - 2 * m * mu 1 y z s + m ^ 2 * mu 0 y z s) * mu 0 y z s := mul_nonneg a p0.le
    have e2 : m ^ 2 * mu 0 y z s = m * mu 1 y z s := by rw [← e]; ring
    rw [e2] at this; nlinarith
  · have e2 : m ^ 3 * mu 0 y z s = m ^ 2 * mu 1 y z s := by rw [← e]; ring
    have : 0 ≤ (mu 3 y z s - m * mu 2 y z s) * mu 0 y z s := mul_nonneg (by linarith) p0.le
    have e3 : (mu 3 y z s - m * mu 2 y z s) * mu 0 y z s = mu 0 y z s * mu 3 y z s - mu 1 y z s * mu 2 y z s := by rw [← e]; ring
    linarith

/-- **Theorem 46, part 2, the start.** With `M = N(y, z)`, `0 ≤ y < z`, `M`, `M'`, `M' / M` and `M'' / M` are above 0 and rise with `s`. -/
theorem start_grows (y0 : 0 ≤ y) (h : y < z) (hsr : s < r) (hr : r * z < 1) :
    (0 < N y z s ∧ N y z s < N y z r) ∧ (0 < N1 y z s ∧ N1 y z s < N1 y z r) ∧ (0 < N1 y z s / N y z s ∧ N1 y z s / N y z s < N1 y z r / N y z r) ∧
      0 < N2 y z s / N y z s ∧ N2 y z s / N y z s < N2 y z r / N y z r := by
  have z0 := y0.trans_lt h
  have hs : s * z < 1 := (mul_lt_mul_of_pos_right hsr z0).trans hr
  obtain ⟨a0, a1, a2⟩ := N_rises y0 h hsr hr
  have inY : ∀ t : ℝ, t * z < 1 → t * y < 1 := fun t ht => by
    rcases le_or_gt t 0 with q | q
    · exact (mul_nonpos_of_nonpos_of_nonneg q y0).trans_lt one_pos
    · exact (mul_lt_mul_of_pos_left h q).trans ht
  have inR : ∀ t ∈ Icc s r, t * z < 1 := fun t ht => (mul_le_mul_of_nonneg_right ht.2 z0.le).trans_lt hr
  have rise : ∀ (j : ℕ), (∀ t : ℝ, t * z < 1 → mu j y z t * mu 1 y z t < (j + 1) * (mu (j + 1) y z t * mu 0 y z t)) → mu j y z s / mu 0 y z s < mu j y z r / mu 0 y z r := fun j k => by
    have d : ∀ t : ℝ, t * z < 1 → HasDerivAt (fun t => mu j y z t / mu 0 y z t) (((j + 1) * mu (j + 1) y z t * mu 0 y z t - mu j y z t * (((0 : ℕ) + 1) * mu (0 + 1) y z t)) / mu 0 y z t ^ 2) t :=
      fun t ht => (mu_slope j (inY t ht) ht).div (mu_slope 0 (inY t ht) ht) (mu_pos 0 y0 h ht).ne'
    refine strictMonoOn_of_deriv_pos (convex_Icc s r) (fun t ht => (d t (inR t ht)).continuousAt.continuousWithinAt) (fun t ht => ?_) ⟨le_rfl, hsr.le⟩ ⟨hsr.le, le_rfl⟩ hsr
    have ht := inR t (interior_subset ht)
    rw [(d t ht).deriv]
    refine div_pos ?_ (pow_pos (mu_pos 0 y0 h ht) 2)
    have := k t ht
    simp only [Nat.cast_zero, zero_add, one_mul]; linarith
  have p := fun j (t : ℝ) (ht : t * z < 1) => mu_pos j y0 h ht
  refine ⟨a0, a1, ⟨div_pos a1.1 a0.1, ?_⟩, div_pos a2.1 a0.1, ?_⟩
  · rw [N1_mu, N1_mu, N_mu, N_mu]
    refine rise 1 fun t ht => ?_
    have := (mu_products y0 h (inY t ht) ht).1
    have := mul_pos (p 0 t ht) (p 2 t ht)
    push_cast; nlinarith
  · rw [N2_mu, N2_mu, N_mu, N_mu, mul_div_assoc, mul_div_assoc]
    refine mul_lt_mul_of_pos_left (rise 2 fun t ht => ?_) two_pos
    have := (mu_products y0 h (inY t ht) ht).2
    have := mul_pos (p 0 t ht) (p 3 t ht)
    push_cast; nlinarith

end Start

/-! ## `ψ` and its slope -/

lemma psi_zero : psi 0 = 1 := by simp [psi]
lemma psi1_zero : psi1 0 = -(1 / 2) := by simp [psi1, kappa1_zero]

/-- **`ψ` falls from 1 to 0.** -/
theorem psi_falls : psi 0 = 1 ∧ StrictAntiOn psi (Ici 0) ∧ Tendsto psi atTop (𝓝 0) := by
  refine ⟨psi_zero, fun a ha b hb h => by have := by_kappa1_falls ha hb h; simp only [psi] at this ⊢; linarith, ?_⟩
  have := by_kappa1_lim.const_add 1
  rwa [add_neg_cancel] at this

lemma psi1_closed {t : ℝ} (ht : 0 < t) : psi1 t = ((1 - t) * exp t - 1) / (exp t - 1) ^ 2 := by
  have n := expm1_ne ht.ne'
  have d : HasDerivAt (fun t => t / (exp t - 1)) ((1 * (exp t - 1) - t * exp t) / (exp t - 1) ^ 2) t := (hasDerivAt_id t).div ((hasDerivAt_exp t).sub_const 1) n
  have e : psi =ᶠ[𝓝 t] fun t => t / (exp t - 1) := by filter_upwards [lt_mem_nhds ht] with r hr using psi_closed (ne_of_gt hr)
  rw [(psi_has_slope t).unique (d.congr_of_eventuallyEq e)]; congr 1; ring

/-- **`ψ'` rises from `-1/2` to 0.** -/
theorem psi1_rises : psi1 0 = -(1 / 2) ∧ StrictMonoOn psi1 (Ici 0) ∧ Tendsto psi1 atTop (𝓝 0) := by
  have c : Continuous psi1 := continuous_kappa1.add (continuous_id.mul continuous_kappa2)
  refine ⟨psi1_zero, strictMonoOn_of_deriv_pos (convex_Ici 0) c.continuousOn fun t ht => ?_, ?_⟩
  · rw [interior_Ici] at ht
    have ht : 0 < t := ht
    have n : 0 < exp t - 1 := by have := add_one_lt_exp ht.ne'; linarith
    -- `(t - 2) e^t + t + 2` is 0 at 0 and rises
    have k : 0 < (t - 2) * exp t + t + 2 := by
      have d : ∀ r : ℝ, HasDerivAt (fun r => (r - 2) * exp r + r + 2) ((r - 1) * exp r + 1) r := fun r =>
        (((((hasDerivAt_id r).sub_const 2).mul (hasDerivAt_exp r)).add (hasDerivAt_id r)).add_const 2).congr_deriv (by simp only [id]; ring)
      have m : StrictMonoOn (fun r => (r - 2) * exp r + r + 2) (Ici 0) := by
        refine strictMonoOn_of_deriv_pos (convex_Ici 0) (fun r _ => (d r).continuousAt.continuousWithinAt) fun r hr => ?_
        rw [interior_Ici] at hr
        have hr : 0 < r := hr
        rw [(d r).deriv]
        have a := add_one_lt_exp (neg_ne_zero.mpr hr.ne')
        have b := mul_lt_mul_of_pos_right a (exp_pos r)
        rw [← exp_add, neg_add_cancel, exp_zero] at b; linarith
      have := m (mem_Ici.mpr le_rfl) (mem_Ici.mpr ht.le) ht
      simpa using this
    have d : HasDerivAt (fun t => ((1 - t) * exp t - 1) / (exp t - 1) ^ 2) (exp t * ((t - 2) * exp t + t + 2) / (exp t - 1) ^ 3) t := by
      refine ((((((hasDerivAt_id t).const_sub 1).mul (hasDerivAt_exp t)).sub_const 1).div (((hasDerivAt_exp t).sub_const 1).pow 2) (pow_pos n 2).ne')).congr_deriv ?_
      have n' := n.ne'
      simp only [Pi.pow_apply, Pi.mul_apply, id]; field_simp; push_cast; ring
    have e : psi1 =ᶠ[𝓝 t] fun t => ((1 - t) * exp t - 1) / (exp t - 1) ^ 2 := by filter_upwards [lt_mem_nhds ht] with r hr using psi1_closed hr
    rw [(d.congr_of_eventuallyEq e).deriv]; positivity
  · have a : Tendsto (fun t : ℝ => t ^ 2 * kappa2 t * t⁻¹) atTop (𝓝 (1 * 0)) := by_kappa2_lim.mul tendsto_inv_atTop_zero
    have b := kappa1_lim.add a
    rw [mul_zero, add_zero] at b
    refine b.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with t ht
    have : t ≠ 0 := ne_of_gt ht
    rw [psi1]; field_simp

lemma psi1_neg {t : ℝ} (ht : 0 ≤ t) : psi1 t < 0 := by
  obtain ⟨-, m, l⟩ := psi1_rises
  have a := m ht (mem_Ici.mpr (by linarith : (0 : ℝ) ≤ t + 1)) (lt_add_one t)
  refine a.trans_le (ge_of_tendsto l ?_)
  filter_upwards [eventually_gt_atTop (t + 1)] with r hr
  exact (m (mem_Ici.mpr (by linarith : (0 : ℝ) ≤ t + 1)) (mem_Ici.mpr (by linarith : (0 : ℝ) ≤ r)) hr).le

/-- **With `λ` held** `M κ'(λ M)` falls as `M` rises, and `M² κ''(λ M)` rises. -/
theorem by_way {l : ℝ} (hl : 0 ≤ l) : StrictAntiOn (fun m => m * kappa1 (l * m)) (Ici 0) ∧ StrictMonoOn (fun m => m ^ 2 * kappa2 (l * m)) (Ici 0) := by
  rcases hl.eq_or_lt with rfl | hl
  · simp only [zero_mul, kappa1_zero, kappa2_zero]
    exact ⟨fun a _ b _ h => by simp only; linarith, fun a ha b _ h => by have := mem_Ici.mp ha; simp only; nlinarith⟩
  · have at_ : ∀ m : ℝ, 0 ≤ m → l * m ∈ Ici (0 : ℝ) := fun m hm => mul_nonneg hl.le hm
    constructor
    · intro a ha b hb h
      have := by_kappa1_falls (at_ a ha) (at_ b hb) (mul_lt_mul_of_pos_left h hl)
      simp only [mul_assoc] at this
      exact lt_of_mul_lt_mul_left this hl.le
    · intro a ha b hb h
      have := by_kappa2_rises (at_ a ha) (at_ b hb) (mul_lt_mul_of_pos_left h hl)
      simp only [mul_pow, mul_assoc] at this
      exact lt_of_mul_lt_mul_left this (sq_nonneg l)

/-- **With `M` held** the first rises with `λ`, and the second falls. -/
theorem by_rate {m : ℝ} (hm : 0 < m) : StrictMonoOn (fun l => m * kappa1 (l * m)) (Ici 0) ∧ StrictAntiOn (fun l => m ^ 2 * kappa2 (l * m)) (Ici 0) := by
  have at_ : ∀ l : ℝ, 0 ≤ l → l * m ∈ Ici (0 : ℝ) := fun l hl => mul_nonneg hl hm.le
  exact ⟨fun a ha b hb h => mul_lt_mul_of_pos_left (kappa1_rises (at_ a ha) (at_ b hb) (mul_lt_mul_of_pos_right h hm)) hm,
    fun a ha b hb h => mul_lt_mul_of_pos_left (kappa2_falls (at_ a ha) (at_ b hb) (mul_lt_mul_of_pos_right h hm)) (pow_pos hm 2)⟩

/-- **Theorem 46, part 2, over a cell.** For `λ₀ ≤ λ ≤ λ₁` and `s₀ ≤ s ≤ s₁` with `s₁ a < 1` each factor of the terms of part 1 lies between two numbers that the ends of `λ` and `s` give, where
`M₀` and `M₁` are `M` at `s₀` and at `s₁`. (`1 / λ` and `1 / λ²`, which are left where one of the two starts is ahead, lie between their values at `λ₀` and `λ₁`, if `λ₀ > 0`.) -/
theorem factors_over_a_cell {y z l l0 l1 s s0 s1 : ℝ} (y0 : 0 ≤ y) (h : y < z) (h0 : 0 ≤ l0) (h1 : l0 ≤ l) (h2 : l ≤ l1) (h3 : s0 ≤ s) (h4 : s ≤ s1) (h5 : s1 * z < 1) :
    let M := N y z s
    let M0 := N y z s0
    let M1 := N y z s1
    (M0 ≤ M ∧ M ≤ M1) ∧ (N1 y z s0 ≤ N1 y z s ∧ N1 y z s ≤ N1 y z s1) ∧ (N1 y z s0 / M0 ≤ N1 y z s / M ∧ N1 y z s / M ≤ N1 y z s1 / M1) ∧
      (N2 y z s0 / M0 ≤ N2 y z s / M ∧ N2 y z s / M ≤ N2 y z s1 / M1) ∧ (M1 * kappa1 (l0 * M1) ≤ M * kappa1 (l * M) ∧ M * kappa1 (l * M) ≤ M0 * kappa1 (l1 * M0)) ∧
      (M0 ^ 2 * kappa2 (l1 * M0) ≤ M ^ 2 * kappa2 (l * M) ∧ M ^ 2 * kappa2 (l * M) ≤ M1 ^ 2 * kappa2 (l0 * M1)) ∧ (psi (l1 * M1) ≤ psi (l * M) ∧ psi (l * M) ≤ psi (l0 * M0)) ∧
      (psi1 (l0 * M0) ≤ psi1 (l * M) ∧ psi1 (l * M) ≤ psi1 (l1 * M1)) ∧
      ((l0 * M0) ^ 2 * kappa2 (l0 * M0) ≤ (l * M) ^ 2 * kappa2 (l * M) ∧ (l * M) ^ 2 * kappa2 (l * M) ≤ (l1 * M1) ^ 2 * kappa2 (l1 * M1)) := by
  intro M M0 M1
  have z0 := (y0.trans_lt h).le
  have hs : s * z < 1 := (mul_le_mul_of_nonneg_right h4 z0).trans_lt h5
  have up : ∀ {a b : ℝ}, a ≤ b → b * z < 1 → N y z a ≤ N y z b ∧ N1 y z a ≤ N1 y z b ∧ N1 y z a / N y z a ≤ N1 y z b / N y z b ∧ N2 y z a / N y z a ≤ N2 y z b / N y z b ∧ 0 < N y z a :=
    fun {a b} hab hb => by
      rcases hab.eq_or_lt with rfl | hab
      · exact ⟨le_rfl, le_rfl, le_rfl, le_rfl, ((start_grows y0 h (sub_one_lt a) hb).1.1).trans (start_grows y0 h (sub_one_lt a) hb).1.2⟩
      · obtain ⟨a1, a2, a3, a4⟩ := start_grows y0 h hab hb
        exact ⟨a1.2.le, a2.2.le, a3.2.le, a4.2.le, a1.1⟩
  obtain ⟨b1, b2, b3, b4, m0⟩ := up h3 hs
  obtain ⟨c1, c2, c3, c4, m⟩ := up h4 h5
  have m1 : 0 < M1 := m.trans_le c1
  have l' := h0.trans h1
  have l1' := l'.trans h2
  have t0 : 0 ≤ l0 * M0 := mul_nonneg h0 m0.le
  have t01 : l0 * M0 ≤ l * M := mul_le_mul h1 b1 m0.le l'
  have t12 : l * M ≤ l1 * M1 := mul_le_mul h2 c1 m.le l1'
  have t : l * M ∈ Ici (0 : ℝ) := t0.trans t01
  have t1 : l1 * M1 ∈ Ici (0 : ℝ) := (t0.trans t01).trans t12
  refine ⟨⟨b1, c1⟩, ⟨b2, c2⟩, ⟨b3, c3⟩, ⟨b4, c4⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩, ?_, ?_⟩
  · exact ((by_rate m1).1.monotoneOn h0 l' h1).trans ((by_way l').1.antitoneOn m.le m1.le c1)
  · exact ((by_way l').1.antitoneOn m0.le m.le b1).trans ((by_rate m0).1.monotoneOn l' l1' h2)
  · exact ((by_rate m0).2.antitoneOn l' l1' h2).trans ((by_way l').2.monotoneOn m0.le m.le b1)
  · exact ((by_way l').2.monotoneOn m.le m1.le c1).trans ((by_rate m1).2.antitoneOn h0 l' h1)
  · exact psi_falls.2.1.antitoneOn t t1 t12
  · exact psi_falls.2.1.antitoneOn t0 t t01
  · exact psi1_rises.2.1.monotoneOn t0 t t01
  · exact psi1_rises.2.1.monotoneOn t t1 t12
  · exact by_kappa2_rises.monotoneOn t0 t t01
  · exact by_kappa2_rises.monotoneOn t t1 t12

/-- **Theorem 46, part 2, where the offset comes to the start at the end of the cell**, `s₁ a = 1`. Then `M`, `M'`, `M' / M` and `M'' / M` are no less than at `s₀`, without an upper end, and the
others lie between their value at `(λ₁, s₀)` or `(λ₀, s₀)` and the limit for large `M`: that is 0 for `ψ` and `ψ'`, 1 for `t² κ''(t)`, and for `M κ'(λ M)` and `M² κ''(λ M)` it is `-1 / λ₀` and
`1 / λ₀²`, which are infinite for `λ₀ = 0`. -/
theorem factors_to_a_start {y z l l0 l1 s s0 : ℝ} (y0 : 0 ≤ y) (h : y < z) (h0 : 0 ≤ l0) (h1 : l0 ≤ l) (h2 : l ≤ l1) (h3 : s0 ≤ s) (hs : s * z < 1) :
    let M := N y z s
    let M0 := N y z s0
    M0 ≤ M ∧ N1 y z s0 ≤ N1 y z s ∧ N1 y z s0 / M0 ≤ N1 y z s / M ∧ N2 y z s0 / M0 ≤ N2 y z s / M ∧ (M * kappa1 (l * M) ≤ M0 * kappa1 (l1 * M0) ∧ (0 < l0 → -(1 / l0) ≤ M * kappa1 (l * M))) ∧
      (M0 ^ 2 * kappa2 (l1 * M0) ≤ M ^ 2 * kappa2 (l * M) ∧ (0 < l0 → M ^ 2 * kappa2 (l * M) ≤ 1 / l0 ^ 2)) ∧ (0 ≤ psi (l * M) ∧ psi (l * M) ≤ psi (l0 * M0)) ∧
      (psi1 (l0 * M0) ≤ psi1 (l * M) ∧ psi1 (l * M) ≤ 0) ∧ (l0 * M0) ^ 2 * kappa2 (l0 * M0) ≤ (l * M) ^ 2 * kappa2 (l * M) ∧ (l * M) ^ 2 * kappa2 (l * M) ≤ 1 := by
  intro M M0
  obtain ⟨⟨a1, -⟩, ⟨a2, -⟩, ⟨a3, -⟩, ⟨a4, -⟩, ⟨-, a5⟩, ⟨a6, -⟩, ⟨-, a7⟩, ⟨a8, -⟩, a9, -⟩ := factors_over_a_cell y0 h h0 h1 h2 h3 le_rfl hs
  have l' := h0.trans h1
  have m : 0 < M := ((start_grows y0 h (sub_one_lt s) hs).1.1).trans (start_grows y0 h (sub_one_lt s) hs).1.2
  have t : 0 ≤ l * M := mul_nonneg l' m.le
  have one : (l * M) ^ 2 * kappa2 (l * M) ≤ 1 := by
    rcases t.eq_or_lt with e | e
    · rw [← e]; norm_num
    · exact (by_kappa2_le e).le
  refine ⟨a1, a2, a3, a4, ⟨a5, fun p0 => ?_⟩, ⟨a6, fun p0 => ?_⟩, ⟨?_, a7⟩, ⟨a8, (psi1_neg t).le⟩, a9, one⟩
  · have lp := p0.trans_le h1
    have b := (by_kappa1_mem t).1
    have c : 1 / l ≤ 1 / l0 := one_div_le_one_div_of_le p0 h1
    have : -(1 / l) ≤ M * kappa1 (l * M) := by rw [neg_le_iff_add_nonneg, ← mul_le_mul_iff_right₀ lp]; rw [mul_add, mul_one_div_cancel lp.ne', mul_zero]; linarith [mul_assoc l M (kappa1 (l * M))]
    linarith
  · have lp := p0.trans_le h1
    have c : 1 / l ^ 2 ≤ 1 / l0 ^ 2 := one_div_le_one_div_of_le (pow_pos p0 2) (pow_le_pow_left₀ h0 h1 2)
    refine le_trans ?_ c
    rw [le_div_iff₀ (pow_pos lp 2)]; linarith [mul_pow l M 2]
  · have := (by_kappa1_mem t).1; rw [psi]; linarith

end Surpyval.MeasureOffsetWindowSquares
