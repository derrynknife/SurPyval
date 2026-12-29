import SurpyvalProofs.FrailtyEnds
import SurpyvalProofs.FrailtyNear

/-!
# Shared frailty: the numbers next to a variance of 0

The bounds `F` and `q` of `docs/proofs/frailty.rst`, after Theorem 10, for the gamma and the inverse
Gaussian, and Theorem 10 (b) with them. (The lognormal's are in `FrailtyNearZeroLognormal`.)
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyNone Surpyval.FrailtyConcave
  Surpyval.FrailtyGamma Surpyval.FrailtyInvGauss Surpyval.FrailtyEnds Surpyval.FrailtyNear

namespace Surpyval.FrailtyNearZero

set_option linter.unusedSectionVars false

/-! ## The gamma -/

lemma psi_gamma {θ : ℝ} (hθ : 0 ≤ θ) (D : ℕ) {H : ℝ} (hH : 0 ≤ H) :
    psi (gammaLaw θ) D H = ∑ k ∈ Finset.range D, log (1 + k * θ) - D * log (1 + θ * H) -
      H * logRatio (θ * H) := by
  have h1 : 0 < 1 + θ * H := by positivity
  have h2 : ∀ k ∈ Finset.range D, (1 + (k : ℝ) * θ) ≠ 0 := fun k _ => by positivity
  have h3 : 0 < ∏ k ∈ Finset.range D, (1 + (k : ℝ) * θ) := Finset.prod_pos fun k _ => by positivity
  rw [psi, mass_gamma_form hθ D hH, log_mul (by positivity) (exp_pos _).ne', log_exp,
    log_mul h3.ne' (by positivity), log_inv, log_pow, log_prod h2]
  ring

lemma logRatio_bounds {x : ℝ} (hx : 0 ≤ x) : 1 - x / 2 ≤ logRatio x ∧ logRatio x ≤ 1 := by
  rcases hx.eq_or_lt with rfl | h
  · rw [logRatio_zero]; norm_num
  · have e : logRatio x = log (1 + x) / x := by rw [← logRatio_mul]; field_simp
    rw [e, div_le_one h, le_div_iff₀ h]
    refine ⟨?_, by linarith [log_le_sub_one_of_pos (show 0 < 1 + x by linarith)]⟩
    -- `log (1 + x) ≥ x - x² / 2`
    have := nonneg_of_deriv (T := x) (f := fun t => log (1 + t) - (t - t ^ 2 / 2))
      (f' := fun t => 1 / (1 + t) - (1 - t)) (by simp) (fun t ht => ?_) (fun t ht => ?_)
      (t := x) ⟨hx, le_rfl⟩
    · nlinarith
    · have h1 : 1 + t ≠ 0 := by have := ht.1; positivity
      refine ((((hasDerivAt_id' t).const_add 1).log h1).sub ((hasDerivAt_id' t).sub
        ((hasDerivAt_pow 2 t).div_const 2))).hasDerivWithinAt.congr_deriv ?_
      simp
    · have h1 : 0 < 1 + t := by have := ht.1; positivity
      rw [sub_nonneg, le_div_iff₀ h1]; nlinarith [sq_nonneg t]

lemma sum_range_id (D : ℕ) : ∑ k ∈ Finset.range D, (k : ℝ) = D * (D - 1) / 2 := by
  induction D with
  | zero => simp
  | succ D ih => rw [Finset.sum_range_succ, ih]; push_cast; ring

/-- The number `F` of the page for the gamma. -/
theorem gamma_up {θ θ₁ : ℝ} (hθ : 0 ≤ θ) (h₁ : θ ≤ θ₁) (D : ℕ) {H : ℝ} (hH : 0 ≤ H) :
    psi (gammaLaw θ) D H ≤ psi (gammaLaw 0) D H +
      θ * (D * (D - 1) / 2 - D * H / (1 + θ₁ * H) + H ^ 2 / 2) := by
  rw [psi_gamma hθ D hH, psi_gamma le_rfl D hH]
  have a1 : ∑ k ∈ Finset.range D, log (1 + k * θ) ≤ θ * (D * (D - 1) / 2) := by
    rw [← sum_range_id, Finset.mul_sum]
    refine Finset.sum_le_sum fun k _ => ?_
    have := log_le_sub_one_of_pos (show 0 < 1 + (k : ℝ) * θ by positivity)
    linarith
  have hx : 0 ≤ θ * H := by positivity
  have hx1 : θ * H ≤ θ₁ * H := by gcongr
  have a2 : θ * H / (1 + θ₁ * H) ≤ log (1 + θ * H) := by
    have := one_sub_inv_le_log_of_pos (show 0 < 1 + θ * H by positivity)
    refine le_trans ?_ this
    have e : 1 - (1 + θ * H)⁻¹ = θ * H / (1 + θ * H) := by field_simp; ring
    rw [e]; gcongr
  have a3 := (logRatio_bounds hx).1
  have a4 := mul_le_mul_of_nonneg_left a2 (Nat.cast_nonneg D : (0 : ℝ) ≤ D)
  have a5 := mul_le_mul_of_nonneg_left a3 hH
  have e : θ * (D * H / (1 + θ₁ * H)) = D * (θ * H / (1 + θ₁ * H)) := by ring
  simp only [mul_zero, add_zero, log_one, Finset.sum_const_zero, zero_mul, logRatio_zero, mul_one]
  nlinarith

/-- The number `q` of the page for the gamma. -/
theorem gamma_low {θ : ℝ} (hθ : 0 ≤ θ) (D : ℕ) {H : ℝ} (hH : 0 ≤ H) :
    psi (gammaLaw 0) D H - θ * (D * H) ≤ psi (gammaLaw θ) D H := by
  rw [psi_gamma hθ D hH, psi_gamma le_rfl D hH]
  have a1 : 0 ≤ ∑ k ∈ Finset.range D, log (1 + k * θ) :=
    Finset.sum_nonneg fun k _ => log_nonneg (by
      have : 0 ≤ (k : ℝ) * θ := by positivity
      linarith)
  have hx : 0 ≤ θ * H := by positivity
  have a2 := log_le_sub_one_of_pos (show 0 < 1 + θ * H by positivity)
  have a3 := (logRatio_bounds hx).2
  have a4 := mul_le_mul_of_nonneg_left a2 (Nat.cast_nonneg D : (0 : ℝ) ≤ D)
  have a5 := mul_le_mul_of_nonneg_left a3 hH
  simp only [mul_zero, add_zero, log_one, Finset.sum_const_zero, zero_mul, logRatio_zero, mul_one]
  nlinarith

/-- The second majorant of the page for the gamma: `ψ` at any `θ ≤ θ₁` is at most
`log ∏ (1 + k θ₁) - log (1 + θ₁ H) / θ₁`. -/
theorem gamma_majorant {θ θ₁ : ℝ} (hθ : 0 ≤ θ) (h₁ : θ ≤ θ₁) (h₁0 : 0 < θ₁) (D : ℕ) {H : ℝ}
    (hH : 0 ≤ H) :
    psi (gammaLaw θ) D H ≤ log (∏ k ∈ Finset.range D, (1 + (k : ℝ) * θ₁)) - log (1 + θ₁ * H) / θ₁ := by
  rw [psi_gamma hθ D hH, log_prod fun k _ => by positivity]
  have a1 : ∑ k ∈ Finset.range D, log (1 + (k : ℝ) * θ) ≤ ∑ k ∈ Finset.range D, log (1 + (k : ℝ) * θ₁) :=
    Finset.sum_le_sum fun k _ => log_le_log (by positivity) (by gcongr)
  have a2 : 0 ≤ (D : ℝ) * log (1 + θ * H) := by
    have := log_nonneg (show 1 ≤ 1 + θ * H by nlinarith)
    positivity
  have a3 : log (1 + θ₁ * H) / θ₁ ≤ H * logRatio (θ * H) := by
    rcases hθ.eq_or_lt with rfl | h
    · rw [zero_mul, logRatio_zero, mul_one, div_le_iff₀ h₁0]
      linarith [log_le_sub_one_of_pos (show 0 < 1 + θ₁ * H by positivity)]
    · have e : H * logRatio (θ * H) = log (1 + θ * H) / θ := by rw [← logRatio_mul]; field_simp
      rw [e, div_le_div_iff₀ h₁0 h]
      -- concavity of the log, between 1 and `1 + θ₁ H`
      have c := strictConcaveOn_log_Ioi.concaveOn.2 (show (1 : ℝ) ∈ Ioi 0 by simp)
        (show 1 + θ₁ * H ∈ Ioi (0 : ℝ) from by simp; positivity)
        (show 0 ≤ 1 - θ / θ₁ by rw [sub_nonneg, div_le_one h₁0]; exact h₁)
        (show 0 ≤ θ / θ₁ by positivity) (by ring)
      simp only [smul_eq_mul, log_one, mul_zero, zero_add] at c
      rw [show (1 - θ / θ₁) * 1 + θ / θ₁ * (1 + θ₁ * H) = 1 + θ * H by field_simp; ring] at c
      have := mul_le_mul_of_nonneg_right c h₁0.le
      have e2 : θ / θ₁ * log (1 + θ₁ * H) * θ₁ = log (1 + θ₁ * H) * θ := by field_simp
      linarith
  linarith

/-! ## The inverse Gaussian -/

/-- `q_{D+1, k+1} = q_{D, k+1} + 2 (D + k) q_{D, k}`. -/
lemma Q_coeff_succ (D k : ℕ) : (Q (D + 1)).coeff (k + 1) = (Q D).coeff (k + 1) + 2 * (D + k) * (Q D).coeff k := by
  have e : Q (D + 1) = Q D + Polynomial.C (2 * (D : ℝ)) * (Polynomial.X * Q D) +
      Polynomial.C 2 * (Polynomial.X * (Polynomial.X * Polynomial.derivative (Q D))) := by
    rw [Q]; simp only [map_mul, Polynomial.C_ofNat, map_natCast]; ring
  rw [e]
  simp only [Polynomial.coeff_add, Polynomial.coeff_C_mul, Polynomial.coeff_X_mul]
  cases k with
  | zero => simp
  | succ k => rw [Polynomial.coeff_X_mul, Polynomial.coeff_derivative]; push_cast; ring

lemma Q_coeff_zero (D : ℕ) : (Q D).coeff 0 = 1 := by
  induction D with
  | zero => simp [Q]
  | succ D ih => rw [Q]; simp [Polynomial.mul_coeff_zero, ih]

lemma Q_coeff_nonneg (D k : ℕ) : 0 ≤ (Q D).coeff k := by
  induction D generalizing k with
  | zero => rw [Q, Polynomial.coeff_one]; split_ifs <;> norm_num
  | succ D ih =>
    cases k with
    | zero => rw [Q_coeff_zero]; norm_num
    | succ k => rw [Q_coeff_succ]; have := ih k; have := ih (k + 1); positivity

/-- `(k + 1) C_{k+1} = C_k (D (D - 1) - k (k + 1))`, as on the page. -/
lemma Q_coeff_step (D k : ℕ) (hD : 1 ≤ D) :
    ((k : ℝ) + 1) * (Q D).coeff (k + 1) = (Q D).coeff k * (D * (D - 1) - k * (k + 1)) := by
  induction D, hD using Nat.le_induction generalizing k with
  | base =>
    have : Q 1 = 1 := by simp [Q]
    rw [this, Polynomial.coeff_one, Polynomial.coeff_one]
    cases k <;> simp
  | succ D hD ih =>
    have h1 := ih k
    rw [Q_coeff_succ]
    cases k with
    | zero =>
      rw [Q_coeff_zero] at h1 ⊢
      rw [Q_coeff_zero]
      push_cast at *; linarith
    | succ k =>
      have h2 := ih k
      rw [Q_coeff_succ]
      push_cast at *
      linear_combination h1 + (D + k + 2) * h2 * 2

lemma Q_eval_ge {D : ℕ} {s : ℝ} (hs : 0 ≤ s) : 1 ≤ (Q D).eval s := by
  rw [Polynomial.eval_eq_sum_range, Finset.sum_range_succ', Q_coeff_zero, pow_zero, mul_one]
  have : 0 ≤ ∑ k ∈ Finset.range (Q D).natDegree, (Q D).coeff (k + 1) * s ^ (k + 1) :=
    Finset.sum_nonneg fun k _ => mul_nonneg (Q_coeff_nonneg D _) (by positivity)
  linarith

/-- The log of `Q` rises by at most `D (D - 1)` for each unit. -/
lemma Q_eval_le {D : ℕ} {s : ℝ} (hs : 0 ≤ s) : (Q D).eval s ≤ exp (D * (D - 1) * s) := by
  rcases Nat.eq_zero_or_pos D with rfl | hD
  · simp [Q]
  have hd (x : ℝ) (hx : 0 ≤ x) : (Polynomial.derivative (Q D)).eval x ≤ D * (D - 1) * (Q D).eval x := by
    set N := (Q D).natDegree + 1
    have e1 : (Polynomial.derivative (Q D)).eval x = ∑ k ∈ Finset.range N, (Polynomial.derivative (Q D)).coeff k * x ^ k :=
      Polynomial.eval_eq_sum_range' ((Polynomial.natDegree_derivative_le _).trans_lt (by omega)) x
    have e2 : (Q D).eval x = ∑ k ∈ Finset.range N, (Q D).coeff k * x ^ k :=
      Polynomial.eval_eq_sum_range' (Nat.lt_succ_self _) x
    rw [e1, e2, Finset.mul_sum]
    refine Finset.sum_le_sum fun k _ => ?_
    rw [Polynomial.coeff_derivative, mul_comm ((Q D).coeff (k + 1)), Q_coeff_step D k hD, ← mul_assoc]
    refine mul_le_mul_of_nonneg_right ?_ (by positivity)
    have := mul_nonneg (Q_coeff_nonneg D k) (show (0 : ℝ) ≤ k * (k + 1) by positivity)
    linarith
  set M : ℝ := D * (D - 1)
  have := nonneg_of_deriv (T := s) (f := fun t => 1 - (Q D).eval t * exp (-(M * t)))
    (f' := fun t => (M * (Q D).eval t - (Polynomial.derivative (Q D)).eval t) * exp (-(M * t)))
    (by simp [← Polynomial.coeff_zero_eq_eval_zero, Q_coeff_zero]) (fun t _ => ?_) (fun t ht => ?_)
    (t := s) ⟨hs, le_rfl⟩
  · have h : (Q D).eval s * exp (-(M * s)) ≤ 1 := by linarith
    rwa [exp_neg, ← div_eq_mul_inv, div_le_one (exp_pos _)] at h
  · refine ((((Q D).hasDerivAt t).mul (((hasDerivAt_id' t).const_mul M).fun_neg.exp)).const_sub 1
      ).hasDerivWithinAt.congr_deriv ?_
    ring
  · exact mul_nonneg (sub_nonneg.mpr (hd t ht.1)) (exp_pos _).le

/-- `ψ` for the inverse Gaussian, as on the page. -/
lemma psi_invGauss {θ : ℝ} (hθ : 0 ≤ θ) (D : ℕ) {H : ℝ} (hH : 0 < H) :
    psi (invGaussLaw θ) D H = -(2 * H / (1 + √(1 + 2 * θ * H))) - D * (1 / 2 * log (1 + 2 * θ * H)) +
      log ((Q D).eval (θ / (2 * √(1 + 2 * θ * H)))) := by
  have hr : 0 < √(1 + 2 * θ * H) := sqrt_pos.mpr (by positivity)
  have hQ := Q_eval_ge (D := D) (s := θ / (2 * √(1 + 2 * θ * H))) (by positivity)
  rw [psi, mass_invGauss hθ D hH, log_mul (by positivity) (by positivity), log_mul (exp_pos _).ne' (by positivity),
    log_exp, log_inv, log_pow, log_sqrt (by positivity)]
  ring

/-- The number `F` of the page for the inverse Gaussian: the gamma's with `2 θ₁` in the middle term. -/
theorem invGauss_up {θ θ₁ : ℝ} (hθ : 0 ≤ θ) (h₁ : θ ≤ θ₁) (D : ℕ) {H : ℝ} (hH : 0 < H) :
    psi (invGaussLaw θ) D H ≤ psi (invGaussLaw 0) D H +
      θ * (D * (D - 1) / 2 - D * H / (1 + 2 * θ₁ * H) + H ^ 2 / 2) := by
  rw [psi_invGauss hθ D hH, invGaussLaw_zero, psi, mass_dirac, log_exp]
  set ρ := √(1 + 2 * θ * H)
  have hr2 : ρ ^ 2 = 1 + 2 * θ * H := sq_sqrt (by positivity)
  have hr1 : 1 ≤ ρ := one_le_sqrt.mpr (by nlinarith [mul_nonneg hθ hH.le])
  have a1 : -(2 * H / (1 + ρ)) ≤ -H + θ * (H ^ 2 / 2) := by
    rw [← sub_nonneg]
    have e : -H + θ * (H ^ 2 / 2) - -(2 * H / (1 + ρ)) = H * (ρ - 1) ^ 2 * (ρ + 3) / (4 * (1 + ρ)) := by
      have : θ * H = (ρ ^ 2 - 1) / 2 := by linarith
      have e1 : θ * (H ^ 2 / 2) = H * ((ρ ^ 2 - 1) / 2) / 2 := by rw [← this]; ring
      rw [e1]; field_simp; ring
    rw [e]
    have : 0 ≤ ρ + 3 := by linarith
    positivity
  have a2 : 2 * θ * H / (1 + 2 * θ₁ * H) ≤ log (1 + 2 * θ * H) := by
    have := one_sub_inv_le_log_of_pos (show 0 < 1 + 2 * θ * H by positivity)
    refine le_trans ?_ this
    have e : 1 - (1 + 2 * θ * H)⁻¹ = 2 * θ * H / (1 + 2 * θ * H) := by field_simp; ring
    rw [e]; gcongr
  have a3 : log ((Q D).eval (θ / (2 * ρ))) ≤ D * (D - 1) * (θ / 2) := by
    have hs : 0 ≤ θ / (2 * ρ) := by positivity
    have h := log_le_log (by linarith [Q_eval_ge (D := D) hs]) (Q_eval_le (D := D) hs)
    rw [log_exp] at h
    refine h.trans ?_
    have hM : 0 ≤ (D : ℝ) * (D - 1) := by
      rcases Nat.eq_zero_or_pos D with rfl | hD
      · simp
      · have : (1 : ℝ) ≤ D := by exact_mod_cast hD
        have : 0 ≤ (D : ℝ) - 1 := by linarith
        positivity
    refine mul_le_mul_of_nonneg_left ?_ hM
    exact div_le_div_of_nonneg_left hθ (by norm_num) (by linarith)
  have a4 := mul_le_mul_of_nonneg_left a2 (show (0 : ℝ) ≤ D / 2 by positivity)
  have e : θ * (D * H / (1 + 2 * θ₁ * H)) = D / 2 * (2 * θ * H / (1 + 2 * θ₁ * H)) := by ring
  nlinarith

/-- The number `q` of the page for the inverse Gaussian. -/
theorem invGauss_low {θ : ℝ} (hθ : 0 ≤ θ) (D : ℕ) {H : ℝ} (hH : 0 < H) :
    psi (invGaussLaw 0) D H - θ * (D * H) ≤ psi (invGaussLaw θ) D H := by
  rw [psi_invGauss hθ D hH, invGaussLaw_zero, psi, mass_dirac, log_exp]
  set ρ := √(1 + 2 * θ * H)
  have hr1 : 1 ≤ ρ := one_le_sqrt.mpr (by nlinarith [mul_nonneg hθ hH.le])
  have a1 : 2 * H / (1 + ρ) ≤ H := by rw [div_le_iff₀ (by positivity)]; nlinarith
  have a2 := log_le_sub_one_of_pos (show 0 < 1 + 2 * θ * H by positivity)
  have a3 : 0 ≤ log ((Q D).eval (θ / (2 * ρ))) := log_nonneg (Q_eval_ge (by positivity))
  have a4 := mul_le_mul_of_nonneg_left a2 (show (0 : ℝ) ≤ D / 2 by positivity)
  nlinarith

/-! ## Theorem 10 (b) with these numbers -/

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  (d : Data κ ι γ F)

/-- **Theorem 10 (b)** of `frailty.rst` *for the gamma*, with the page's `F` and `q`. -/
theorem gamma_near_zero (hs : d.Spans) {B : Set (κ → ℝ)} (hB : IsClosed B) (hBr : B ⊆ d.range) {φ₀ : κ → ℝ}
    (h₀ : φ₀ ∈ interior B) {θ₁ F₁ M : ℝ}
    (hF : ∀ φ ∈ B, ∑ g, ((d.count g : ℝ) * (d.count g - 1) / 2 -
      d.count g * d.hazard φ g / (1 + θ₁ * d.hazard φ g) + d.hazard φ g ^ 2 / 2) ≤ F₁)
    (edge : ∀ φ ∈ frontier B, d.logLik φ (gammaLaw 0) < d.logLik φ₀ (gammaLaw 0) -
      θ₁ * max (F₁ + ∑ g, d.count g * d.hazard φ₀ g) 0)
    (hM : ∀ φ ∈ d.range, d.logLik φ (gammaLaw 0) ≤ M) :
    ∀ φ ∈ d.range, ∀ θ ∈ Icc 0 θ₁, d.logLik φ (gammaLaw θ) ≤ M + θ₁ * max F₁ 0 := by
  refine frailty_near_zero (ℓ := fun φ θ => d.logLik φ (gammaLaw θ))
    (fun θ hθ => (gamma_strict d hs hθ.1).concaveOn) hB h₀ hBr (fun φ hφ θ hθ => ?_) (fun θ hθ => ?_) edge hM
  · have h1 := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) =>
      gamma_up hθ.1 hθ.2 (d.count g) (hazard_nonneg d φ g)
    rw [Finset.sum_add_distrib, ← Finset.mul_sum] at h1
    have h2 := mul_le_mul_of_nonneg_left (hF φ hφ) hθ.1
    simp only [Data.logLik]; linarith
  · have h1 := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) =>
      gamma_low hθ.1 (d.count g) (hazard_nonneg d φ₀ g)
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum] at h1
    simp only [Data.logLik]; linarith

/-- **Theorem 10 (b)** of `frailty.rst` *for the inverse Gaussian*, with the page's `F` and `q`. Every
group has an atom, as on the page. -/
theorem invGauss_near_zero (hs : d.Spans) (hg : ∀ g, ∃ m, d.group m = g) {B : Set (κ → ℝ)}
    (hB : IsClosed B) (hBr : B ⊆ d.range) {φ₀ : κ → ℝ} (h₀ : φ₀ ∈ interior B) {θ₁ F₁ M : ℝ}
    (hF : ∀ φ ∈ B, ∑ g, ((d.count g : ℝ) * (d.count g - 1) / 2 -
      d.count g * d.hazard φ g / (1 + 2 * θ₁ * d.hazard φ g) + d.hazard φ g ^ 2 / 2) ≤ F₁)
    (edge : ∀ φ ∈ frontier B, d.logLik φ (invGaussLaw 0) < d.logLik φ₀ (invGaussLaw 0) -
      θ₁ * max (F₁ + ∑ g, d.count g * d.hazard φ₀ g) 0)
    (hM : ∀ φ ∈ d.range, d.logLik φ (invGaussLaw 0) ≤ M) :
    ∀ φ ∈ d.range, ∀ θ ∈ Icc 0 θ₁, d.logLik φ (invGaussLaw θ) ≤ M + θ₁ * max F₁ 0 := by
  have hp (φ : κ → ℝ) (g : γ) : 0 < d.hazard φ g := by
    obtain ⟨m, rfl⟩ := hg g; exact hazard_pos_of_atom d φ m
  refine frailty_near_zero (ℓ := fun φ θ => d.logLik φ (invGaussLaw θ))
    (fun θ hθ => (invGauss_strict d hs hθ.1).concaveOn) hB h₀ hBr (fun φ hφ θ hθ => ?_) (fun θ hθ => ?_) edge hM
  · have h1 := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) =>
      invGauss_up hθ.1 hθ.2 (d.count g) (hp φ g)
    rw [Finset.sum_add_distrib, ← Finset.mul_sum] at h1
    have h2 := mul_le_mul_of_nonneg_left (hF φ hφ) hθ.1
    simp only [Data.logLik]; linarith
  · have h1 := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) =>
      invGauss_low hθ.1 (d.count g) (hp φ₀ g)
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum] at h1
    simp only [Data.logLik]; linarith

#print axioms gamma_majorant
#print axioms gamma_near_zero
#print axioms invGauss_near_zero

end Surpyval.FrailtyNearZero
