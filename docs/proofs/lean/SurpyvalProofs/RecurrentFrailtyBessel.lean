import SurpyvalProofs.RecurrentFrailtyJ
import SurpyvalProofs.FrailtyInvGauss

/-!
# Recurrent events with an inverse Gaussian frailty: next to a variance of 0

Lemma 7 (b) of `recurrent_frailty.rst`: a bound on what a cluster adds that is exact at `θ = 0`.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyInvGauss Surpyval.RecurrentFrailtyCeiling

namespace Surpyval.RecurrentFrailtyBessel

/-! ## The Bessel polynomials -/

/-- Three terms of the binomial theorem. -/
lemma three_terms {x b : ℝ} (hx : 0 ≤ x) (hb : 0 ≤ b) (k : ℕ) :
    x ^ (k + 2) + (k + 2) * b * x ^ (k + 1) + (k + 2) * (k + 1) / 2 * b ^ 2 * x ^ k ≤ (x + b) ^ (k + 2) := by
  induction k with
  | zero => simp; nlinarith
  | succ k ih =>
    have h1 := mul_le_mul_of_nonneg_right ih (add_nonneg hx hb)
    have h2 : 0 ≤ ((k : ℝ) + 2) * (k + 1) / 2 * b ^ 2 * x ^ k * b := by positivity
    have e : (x + b) ^ (k + 1 + 2) = (x + b) ^ (k + 2) * (x + b) := by ring
    rw [e]
    refine le_trans ?_ h1
    push_cast
    have : (x ^ (k + 2) + (k + 2) * b * x ^ (k + 1) + (k + 2) * (k + 1) / 2 * b ^ 2 * x ^ k) * (x + b) -
        (x ^ (k + 1 + 2) + (k + 1 + 2) * b * x ^ (k + 1 + 1) + (k + 1 + 2) * (k + 1 + 1) / 2 * b ^ 2 * x ^ (k + 1)) =
        ((k : ℝ) + 2) * (k + 1) / 2 * b ^ 2 * x ^ k * b := by ring
    linarith

/-- The coefficients of the `D`-th polynomial are at most those of `exp (D (D - 1) z)`. -/
lemma coeff_le (D : ℕ) : ∀ k, 0 ≤ (Q D).coeff k ∧
    (Q D).coeff k * k.factorial ≤ ((D : ℝ) * (D - 1)) ^ k := by
  induction D with
  | zero =>
    intro k
    rcases k with _ | k
    · simp [Q]
    · simp [Q, Polynomial.coeff_one]
  | succ D ih =>
    have hx : 0 ≤ (D : ℝ) * (D - 1) := by
      rcases D with _ | D
      · simp
      · push_cast; rw [add_sub_cancel_right]; positivity
    have hrec : ∀ k, (Q (D + 1)).coeff (k + 1) = (Q D).coeff (k + 1) + 2 * (D + k) * (Q D).coeff k := by
      intro k
      have h1 : Q (D + 1) = Q D + Polynomial.C (2 * (D : ℝ)) * (Polynomial.X * Q D) +
          Polynomial.C 2 * (Polynomial.X ^ 2 * Polynomial.derivative (Q D)) := by
        simp only [Q, Polynomial.C_mul, Polynomial.C_ofNat, Polynomial.C_eq_natCast]; ring
      rw [h1, Polynomial.coeff_add, Polynomial.coeff_add, Polynomial.coeff_C_mul, Polynomial.coeff_C_mul,
        Polynomial.coeff_X_mul]
      rcases k with _ | k
      · have : (Polynomial.X ^ 2 * Polynomial.derivative (Q D)).coeff (0 + 1) = 0 := by
          rw [Polynomial.coeff_X_pow_mul']; simp
        rw [this]; push_cast; ring
      · have : (Polynomial.X ^ 2 * Polynomial.derivative (Q D)).coeff (k + 1 + 1) = (Q D).coeff (k + 1) * (k + 1) := by
          rw [Polynomial.coeff_X_pow_mul, Polynomial.coeff_derivative]
        rw [this]; push_cast; ring
    have h0 : (Q (D + 1)).coeff 0 = (Q D).coeff 0 := by
      simp [Q, Polynomial.mul_coeff_zero]
    intro k
    rcases k with _ | k
    · rw [h0]; have := ih 0; simpa using this
    · obtain ⟨a1, a2⟩ := ih (k + 1)
      obtain ⟨b1, b2⟩ := ih k
      rw [hrec]
      refine ⟨by positivity, ?_⟩
      set x := (D : ℝ) * (D - 1) with hxd
      have e1 : ((D + 1 : ℕ) : ℝ) * ((D + 1 : ℕ) - 1) = x + 2 * D := by rw [hxd]; push_cast; ring
      rw [e1]
      have h2 : ((Q D).coeff (k + 1) + 2 * (D + k) * (Q D).coeff k) * (k + 1).factorial ≤
          x ^ (k + 1) + 2 * (D + k) * (k + 1) * x ^ k := by
        have h3 := mul_le_mul_of_nonneg_left b2 (show 0 ≤ 2 * ((D : ℝ) + k) * (k + 1) by positivity)
        rw [add_mul]
        have h4 : 2 * ((D : ℝ) + k) * (Q D).coeff k * (k + 1).factorial =
            2 * (D + k) * (k + 1) * ((Q D).coeff k * k.factorial) := by
          rw [Nat.factorial_succ]; push_cast; ring
        rw [h4]; linarith
      refine h2.trans ?_
      rcases k with _ | k
      · simp
      · have h3 := three_terms hx (show 0 ≤ 2 * (D : ℝ) by positivity) k
        have h4 : x ≤ (D : ℝ) ^ 2 := by rw [hxd]; nlinarith [(Nat.cast_nonneg D : (0 : ℝ) ≤ D)]
        have h5 := mul_le_mul_of_nonneg_left h4 (show 0 ≤ 2 * ((k : ℝ) + 1) * (k + 2) * x ^ k by positivity)
        refine le_trans (le_of_eq ?_) ((add_le_add_right h5 (x ^ (k + 2) + 2 * D * (k + 2) * x ^ (k + 1))).trans
          (le_trans (le_of_eq ?_) h3))
        · push_cast; ring
        · ring

lemma poly_le (D : ℕ) {z : ℝ} (hz : 0 ≤ z) : (Q D).eval z ≤ exp (D * (D - 1) * z) := by
  have hx : 0 ≤ (D : ℝ) * (D - 1) := by
    rcases D with _ | D
    · simp
    · push_cast; rw [add_sub_cancel_right]; positivity
  rw [Polynomial.eval_eq_sum_range]
  refine le_trans (Finset.sum_le_sum fun k _ => ?_) (sum_le_exp_of_nonneg (mul_nonneg hx hz) ((Q D).natDegree + 1))
  have h := (coeff_le D k).2
  have hf : 0 < (k.factorial : ℝ) := by positivity
  rw [mul_pow, mul_div_right_comm]
  exact mul_le_mul_of_nonneg_right ((le_div_iff₀ hf).2 h) (pow_nonneg hz _)

/-! ## Lemma 7 (b) -/

/-- `F(B, θ)` of the page, with `q = n (n - 1) / 2`. -/
noncomputable def upper (n : ℕ) (m B θ : ℝ) : ℝ :=
  -B - n * log (1 + θ * B) + (n : ℝ) * (n - 1) / 2 * θ / (1 + θ * B) + m * log (B + θ * B ^ 2 / 2)

/-- The `B` of an integrated intensity `A`: `B + θ B ^ 2 / 2 = A`. -/
noncomputable def root (θ A : ℝ) : ℝ := 2 * A / (1 + √(1 + 2 * θ * A))

lemma root_spec {θ A : ℝ} (hθ : 0 ≤ θ) (hA : 0 < A) :
    0 < root θ A ∧ 1 + θ * root θ A = √(1 + 2 * θ * A) ∧ root θ A + θ * root θ A ^ 2 / 2 = A := by
  set r := √(1 + 2 * θ * A) with hr
  have h1 : 0 ≤ 1 + 2 * θ * A := by positivity
  have hr0 : 0 ≤ r := sqrt_nonneg _
  have hr2 : r ^ 2 = 1 + 2 * θ * A := sq_sqrt h1
  have h2 : 0 < 1 + r := by positivity
  have h3 : 1 + θ * root θ A = r := by
    unfold root; rw [← hr]; field_simp; nlinarith
  refine ⟨by unfold root; positivity, h3, ?_⟩
  have h4 : root θ A * (1 + r) = 2 * A := by unfold root; rw [← hr]; field_simp
  have : root θ A + θ * root θ A ^ 2 / 2 = root θ A * (1 + (1 + θ * root θ A)) / 2 := by ring
  rw [this, h3, h4]; ring

/-- **Lemma 7 (b)** of recurrent_frailty.rst (inverse Gaussian, next to a variance of 0). What a cluster
adds and `m l` is at most `F(B, θ)` at the `B` of its integrated intensity `exp l`; at `θ = 0` the two are
equal. So `J(n, m, θ) - J(n, m, 0)` is at most the difference of the highest values of `F` over `B`. -/
theorem recurrent_invGauss_near_zero (n : ℕ) {m θ : ℝ} (hθ : 0 ≤ θ) :
    (∀ l, psi (invGaussLaw θ) n (exp l) + m * l ≤ upper n m (root θ (exp l)) θ) ∧
    (∀ l, psi (invGaussLaw 0) n (exp l) + m * l = upper n m (exp l) 0) ∧
    ∀ J J₀ S S₀, IsJ invGaussLaw n m θ J → IsJ invGaussLaw n m 0 J₀ →
      IsLUB ((fun B => upper n m B θ) '' Ioi 0) S → IsLUB ((fun B => upper n m B 0) '' Ioi 0) S₀ →
      J - J₀ ≤ S - S₀ := by
  have a : ∀ l, psi (invGaussLaw θ) n (exp l) + m * l ≤ upper n m (root θ (exp l)) θ := fun l => by
    obtain ⟨h1, h2, h3⟩ := root_spec hθ (exp_pos l)
    set r := √(1 + 2 * θ * exp l) with hr
    have hr0 : 0 < r := by rw [← h2]; positivity
    have hz : 0 ≤ θ / (2 * r) := by positivity
    have hm := (invGaussLaw_isFrailty hθ).mass_pos n (exp_pos l)
    have h4 := mass_invGauss hθ n (exp_pos l)
    rw [← hr] at h4
    have h5 : mass (invGaussLaw θ) n (exp l) ≤
        exp (-(root θ (exp l))) * (r ^ n)⁻¹ * exp (n * (n - 1) * (θ / (2 * r))) := by
      rw [h4]
      exact mul_le_mul_of_nonneg_left (poly_le n hz) (by positivity)
    have h6 := log_le_log hm h5
    rw [log_mul (by positivity) (exp_pos _).ne', log_mul (exp_pos _).ne' (by positivity), log_exp, log_exp,
      log_inv, log_pow] at h6
    unfold upper
    rw [h2, h3, log_exp, psi]
    have h7 : (n : ℝ) * (n - 1) * (θ / (2 * r)) = n * (n - 1) / 2 * θ / r := by field_simp
    linarith
  have b : ∀ l, psi (invGaussLaw 0) n (exp l) + m * l = upper n m (exp l) 0 := fun l => by
    rw [invGaussLaw_zero, psi, mass_dirac, log_exp]; simp [upper]
  refine ⟨a, b, fun J J₀ S S₀ hJ hJ₀ hS hS₀ => ?_⟩
  have h1 : J ≤ S := hJ.2 (by
    rintro _ ⟨l, rfl⟩
    exact (a l).trans (hS.1 ⟨_, (root_spec hθ (exp_pos l)).1, rfl⟩))
  have h2 : S₀ ≤ J₀ := hS₀.2 (by
    rintro _ ⟨B, hB, rfl⟩
    have h3 : psi (invGaussLaw 0) n (exp (log B)) + m * log B ≤ J₀ := hJ₀.1 ⟨log B, rfl⟩
    rw [b, exp_log (show 0 < B from hB)] at h3
    exact h3)
  linarith

end Surpyval.RecurrentFrailtyBessel

#print axioms Surpyval.RecurrentFrailtyBessel.recurrent_invGauss_near_zero
