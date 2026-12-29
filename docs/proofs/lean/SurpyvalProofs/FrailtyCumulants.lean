import SurpyvalProofs.FrailtyInspected

/-!
# The derivatives of the log of a unit's likelihood

The numbers of Theorem 19a of `docs/proofs/frailty.rst`: for a unit inspected they are the cumulants of an
exponential variable known to lie between two hazards.
-/

open MeasureTheory Real Set Filter Topology
open Surpyval.FrailtyInspected

namespace Surpyval.FrailtyCumulants

/-- `∫ y ^ j exp (-u y)` over `[0, Δ]`. -/
noncomputable def part (Δ : ℝ) (j : ℕ) (u : ℝ) : ℝ := ∫ y in (0 : ℝ)..Δ, y ^ j * exp (-(u * y))

lemma part_integrable (Δ : ℝ) (j : ℕ) (u : ℝ) : IntervalIntegrable (fun y => y ^ j * exp (-(u * y))) volume 0 Δ :=
  (by fun_prop : Continuous fun y : ℝ => y ^ j * exp (-(u * y))).intervalIntegrable _ _

lemma part_pos {Δ : ℝ} (hΔ : 0 < Δ) (j : ℕ) (u : ℝ) : 0 < part Δ j u :=
  intervalIntegral.intervalIntegral_pos_of_pos_on (part_integrable Δ j u) (fun y hy => by
    have := hy.1; positivity) hΔ

lemma part_deriv {Δ : ℝ} (hΔ : 0 < Δ) (j : ℕ) (u : ℝ) : HasDerivAt (part Δ j) (-part Δ (j + 1) u) u := by
  have h := (intervalIntegral.hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume) (a := 0) (b := Δ)
    (F := fun u y => y ^ j * exp (-(u * y))) (F' := fun u y => -(y ^ (j + 1) * exp (-(u * y)))) (x₀ := u)
    (s := Metric.ball u 1) (bound := fun _ => Δ ^ (j + 1) * exp ((|u| + 1) * Δ)) (Metric.ball_mem_nhds u one_pos)
    (Eventually.of_forall fun v => (by fun_prop : Continuous fun y : ℝ => y ^ j * exp (-(v * y))).aestronglyMeasurable)
    (part_integrable Δ j u)
    (by fun_prop : Continuous fun y : ℝ => -(y ^ (j + 1) * exp (-(u * y)))).aestronglyMeasurable
    (ae_of_all _ fun y hy v hv => ?_) (by simp) (ae_of_all _ fun y _ v _ => ?_)).2
  · refine h.congr_deriv ?_
    rw [intervalIntegral.integral_neg]; rfl
  · rw [uIoc_of_le hΔ.le] at hy
    have y0 := hy.1
    rw [norm_neg, Real.norm_of_nonneg (by positivity)]
    have hv' : |v| ≤ |u| + 1 := by
      have := abs_sub_abs_le_abs_sub v u
      rw [Metric.mem_ball, Real.dist_eq] at hv; linarith
    have h1 : -(v * y) ≤ (|u| + 1) * Δ := by
      calc -(v * y) ≤ |v| * y := by nlinarith [neg_abs_le v]
        _ ≤ (|u| + 1) * Δ := by gcongr; exact hy.2
    gcongr
    exact hy.2
  · refine ((((hasDerivAt_id' v).mul_const y).fun_neg.exp).const_mul (y ^ j)).congr_deriv ?_
    ring

lemma part_step {Δ : ℝ} (j : ℕ) (u : ℝ) :
    u * part Δ (j + 1) u = (j + 1) * part Δ j u - Δ ^ (j + 1) * exp (-(u * Δ)) := by
  have d (y : ℝ) : HasDerivAt (fun y => -(y ^ (j + 1) * exp (-(u * y))))
      (u * (y ^ (j + 1) * exp (-(u * y))) - (j + 1) * (y ^ j * exp (-(u * y)))) y := by
    refine (((hasDerivAt_pow (j + 1) y).fun_mul (((hasDerivAt_id' y).const_mul u).fun_neg.exp)).fun_neg).congr_deriv ?_
    push_cast; ring
  have := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := 0) (b := Δ) (fun y _ => d y)
    (((part_integrable Δ (j + 1) u).const_mul u).sub ((part_integrable Δ j u).const_mul (j + 1)))
  rw [intervalIntegral.integral_sub ((part_integrable Δ (j + 1) u).const_mul u)
    ((part_integrable Δ j u).const_mul (j + 1)), intervalIntegral.integral_const_mul,
    intervalIntegral.integral_const_mul] at this
  simp only [ne_eq, Nat.succ_ne_zero, not_false_eq_true, zero_pow, zero_mul, neg_zero, sub_zero]
    at this
  unfold part; linarith

lemma part_zero {Δ : ℝ} {u : ℝ} : u * part Δ 0 u = 1 - exp (-(u * Δ)) := by
  have d (y : ℝ) : HasDerivAt (fun y => -exp (-(u * y))) (u * (y ^ 0 * exp (-(u * y)))) y := by
    refine ((((hasDerivAt_id' y).const_mul u).fun_neg.exp).fun_neg).congr_deriv ?_; ring
  have := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := 0) (b := Δ) (fun y _ => d y)
    ((part_integrable Δ 0 u).const_mul u)
  rw [intervalIntegral.integral_const_mul] at this
  simp only [mul_zero, neg_zero, exp_zero] at this
  unfold part; linarith

/-- The mean of `Y ^ j`, for `Y` exponential with the rate `u` and known to lie below `Δ`. -/
noncomputable def mean (Δ : ℝ) (j : ℕ) (u : ℝ) : ℝ := part Δ j u / part Δ 0 u

variable {Δ u : ℝ}

lemma mean_zero (hΔ : 0 < Δ) : mean Δ 0 u = 1 := div_self (part_pos hΔ 0 u).ne'

lemma mean_pos (hΔ : 0 < Δ) (j : ℕ) : 0 < mean Δ j u := div_pos (part_pos hΔ j u) (part_pos hΔ 0 u)

lemma mean_le (hΔ : 0 < Δ) (hu : 0 < u) (j : ℕ) : mean Δ j u ≤ j.factorial / u ^ j := by
  induction j with
  | zero => rw [mean_zero hΔ]; simp
  | succ j ih =>
    have h := part_step (Δ := Δ) j u
    have p0 := part_pos hΔ 0 u
    have h1 : u * mean Δ (j + 1) u ≤ (j + 1) * mean Δ j u := by
      have : 0 ≤ Δ ^ (j + 1) * exp (-(u * Δ)) := by positivity
      unfold mean
      rw [← mul_div_assoc, ← mul_div_assoc]
      exact div_le_div_of_nonneg_right (by linarith) p0.le
    have h2 : u * mean Δ (j + 1) u ≤ (j + 1) * (j.factorial / u ^ j) := h1.trans (by gcongr)
    rw [← le_div_iff₀' hu] at h2
    refine h2.trans_eq ?_
    rw [Nat.factorial_succ]; push_cast; field_simp; ring

lemma mean_deriv (hΔ : 0 < Δ) (j : ℕ) (u : ℝ) :
    HasDerivAt (mean Δ j) (-mean Δ (j + 1) u + mean Δ j u * mean Δ 1 u) u := by
  have p0 := (part_pos hΔ 0 u).ne'
  refine ((part_deriv hΔ j u).fun_div (part_deriv hΔ 0 u) p0).congr_deriv ?_
  unfold mean; field_simp; ring

/-! ## The cumulants -/

/-- The variance of `Y`. -/
noncomputable def cum₂ (Δ u : ℝ) : ℝ := mean Δ 2 u - mean Δ 1 u ^ 2

/-- The third cumulant of `Y`. -/
noncomputable def cum₃ (Δ u : ℝ) : ℝ := mean Δ 3 u - 3 * mean Δ 1 u * mean Δ 2 u + 2 * mean Δ 1 u ^ 3

/-- The fourth cumulant of `Y`. -/
noncomputable def cum₄ (Δ u : ℝ) : ℝ := mean Δ 4 u - 4 * mean Δ 1 u * mean Δ 3 u - 3 * mean Δ 2 u ^ 2 +
  12 * mean Δ 1 u ^ 2 * mean Δ 2 u - 6 * mean Δ 1 u ^ 4

lemma cum_derivs (hΔ : 0 < Δ) (u : ℝ) : HasDerivAt (mean Δ 1) (-cum₂ Δ u) u ∧ HasDerivAt (cum₂ Δ) (-cum₃ Δ u) u ∧
    HasDerivAt (cum₃ Δ) (-cum₄ Δ u) u := by
  have d1 := mean_deriv hΔ 1 u
  have d2 := mean_deriv hΔ 2 u
  have d3 := mean_deriv hΔ 3 u
  refine ⟨d1.congr_deriv (by unfold cum₂; ring), ?_, ?_⟩
  · refine (d2.fun_sub (d1.fun_pow 2)).congr_deriv ?_
    unfold cum₃; push_cast; ring
  · refine ((d3.fun_sub ((d1.const_mul 3).fun_mul d2)).fun_add ((d1.fun_pow 3).const_mul 2)).congr_deriv ?_
    unfold cum₄; push_cast; ring

/-- The mean of a function of `Y` that is a polynomial of the fourth order. -/
lemma mean_poly (hΔ : 0 < Δ) (a₀ a₁ a₂ a₃ a₄ : ℝ) :
    a₀ + a₁ * mean Δ 1 u + a₂ * mean Δ 2 u + a₃ * mean Δ 3 u + a₄ * mean Δ 4 u =
      (∫ y in (0 : ℝ)..Δ, (a₀ + a₁ * y + a₂ * y ^ 2 + a₃ * y ^ 3 + a₄ * y ^ 4) * exp (-(u * y))) / part Δ 0 u := by
  have p0 := (part_pos hΔ 0 u).ne'
  have i := part_integrable Δ
  have e : (fun y : ℝ => (a₀ + a₁ * y + a₂ * y ^ 2 + a₃ * y ^ 3 + a₄ * y ^ 4) * exp (-(u * y))) =
      fun y => (((a₀ * (y ^ 0 * exp (-(u * y))) + a₁ * (y ^ 1 * exp (-(u * y)))) + a₂ * (y ^ 2 * exp (-(u * y)))) +
        a₃ * (y ^ 3 * exp (-(u * y)))) + a₄ * (y ^ 4 * exp (-(u * y))) := by
    ext y; ring
  have c (j : ℕ) (a : ℝ) := (i j u).const_mul a
  rw [e, intervalIntegral.integral_add ((((c 0 a₀).add (c 1 a₁)).add (c 2 a₂)).add (c 3 a₃)) (c 4 a₄),
    intervalIntegral.integral_add (((c 0 a₀).add (c 1 a₁)).add (c 2 a₂)) (c 3 a₃),
    intervalIntegral.integral_add ((c 0 a₀).add (c 1 a₁)) (c 2 a₂),
    intervalIntegral.integral_add (c 0 a₀) (c 1 a₁)]
  simp only [intervalIntegral.integral_const_mul]
  change _ = (a₀ * part Δ 0 u + a₁ * part Δ 1 u + a₂ * part Δ 2 u + a₃ * part Δ 3 u + a₄ * part Δ 4 u) / part Δ 0 u
  unfold mean; field_simp

/-- Two such polynomials, one below the other on `[0, Δ]`, have means in that order. -/
lemma mean_poly_le (hΔ : 0 < Δ) {a₀ a₁ a₂ a₃ a₄ b₀ b₁ b₂ b₃ b₄ : ℝ}
    (h : ∀ y ∈ Icc 0 Δ, a₀ + a₁ * y + a₂ * y ^ 2 + a₃ * y ^ 3 + a₄ * y ^ 4 ≤
      b₀ + b₁ * y + b₂ * y ^ 2 + b₃ * y ^ 3 + b₄ * y ^ 4) :
    a₀ + a₁ * mean Δ 1 u + a₂ * mean Δ 2 u + a₃ * mean Δ 3 u + a₄ * mean Δ 4 u ≤
      b₀ + b₁ * mean Δ 1 u + b₂ * mean Δ 2 u + b₃ * mean Δ 3 u + b₄ * mean Δ 4 u := by
  rw [mean_poly hΔ, mean_poly hΔ]
  have := part_pos hΔ 0 u
  gcongr
  refine intervalIntegral.integral_mono_on hΔ.le ?_ ?_ fun y hy => ?_
  · exact (by fun_prop : Continuous fun y : ℝ => (a₀ + a₁ * y + a₂ * y ^ 2 + a₃ * y ^ 3 + a₄ * y ^ 4) *
      exp (-(u * y))).intervalIntegrable _ _
  · exact (by fun_prop : Continuous fun y : ℝ => (b₀ + b₁ * y + b₂ * y ^ 2 + b₃ * y ^ 3 + b₄ * y ^ 4) *
      exp (-(u * y))).intervalIntegrable _ _
  · have := h y hy; gcongr

lemma mean_one_le (hΔ : 0 < Δ) : mean Δ 1 u ≤ Δ := by
  have := mean_poly_le (u := u) hΔ (a₀ := 0) (a₁ := 1) (a₂ := 0) (a₃ := 0) (a₄ := 0) (b₀ := Δ) (b₁ := 0) (b₂ := 0)
    (b₃ := 0) (b₄ := 0) fun y hy => by linarith [hy.2]
  linarith

/-- The variance in closed form: `1 / u² - Δ² exp (-u Δ) / (1 - exp (-u Δ))²`. -/
lemma cum₂_eq (hΔ : 0 < Δ) (hu : 0 < u) :
    cum₂ Δ u = 1 / u ^ 2 - Δ ^ 2 * exp (-(u * Δ)) / (1 - exp (-(u * Δ))) ^ 2 := by
  have h0 := part_zero (Δ := Δ) (u := u)
  have h1 := part_step (Δ := Δ) 0 u
  have h2 := part_step (Δ := Δ) 1 u
  have p0 := part_pos hΔ 0 u
  have hb : 0 < 1 - exp (-(u * Δ)) := by rw [← h0]; positivity
  set b := exp (-(u * Δ))
  have e0 : part Δ 0 u = (1 - b) / u := by field_simp; linarith
  have e1 : part Δ 1 u = ((1 - b) / u - Δ * b) / u := by
    rw [eq_div_iff hu.ne', ← e0]; norm_num at h1; linarith
  have e2 : part Δ 2 u = (2 * (((1 - b) / u - Δ * b) / u) - Δ ^ 2 * b) / u := by
    rw [eq_div_iff hu.ne', ← e1]; norm_num at h2; linarith
  unfold cum₂ mean
  rw [e0, e1, e2]
  field_simp; ring

/-- The bounds of the page for the cumulants of `Y`. -/
theorem cumulant_bounds (hΔ : 0 < Δ) (hu : 0 < u) :
    (0 ≤ mean Δ 1 u ∧ mean Δ 1 u ≤ Δ ∧ mean Δ 1 u ≤ 1 / u) ∧
    (0 ≤ cum₂ Δ u ∧ cum₂ Δ u ≤ 1 / u ^ 2 ∧ cum₂ Δ u ≤ Δ ^ 2 / 4) ∧
    (|cum₃ Δ u| ≤ Δ * cum₂ Δ u ∧ |cum₃ Δ u| ≤ 28 / u ^ 3) ∧
    (|cum₄ Δ u| ≤ Δ ^ 2 * cum₂ Δ u + 3 * cum₂ Δ u ^ 2 ∧ |cum₄ Δ u| ≤ 72 / u ^ 4 + 3 * cum₂ Δ u ^ 2) := by
  have m0 := (mean_pos (u := u) hΔ 1).le
  have m1 := mean_one_le (u := u) hΔ
  have b1 := mean_le hΔ hu 1
  have b3 := mean_le hΔ hu 3
  have b4 := mean_le hΔ hu 4
  norm_num [Nat.factorial] at b1 b3 b4
  set μ := mean Δ 1 u with hμ
  have dist (y : ℝ) (hy : y ∈ Icc 0 Δ) : |y - μ| ≤ Δ := abs_le.mpr ⟨by linarith [hy.1], by linarith [hy.2]⟩
  -- the central moments, as means of polynomials
  have c2 : cum₂ Δ u = μ ^ 2 + -(2 * μ) * mean Δ 1 u + 1 * mean Δ 2 u + 0 * mean Δ 3 u + 0 * mean Δ 4 u := by
    unfold cum₂; rw [← hμ]; ring
  have n2 : 0 ≤ cum₂ Δ u := by
    have := mean_poly_le (u := u) hΔ (a₀ := 0) (a₁ := 0) (a₂ := 0) (a₃ := 0) (a₄ := 0) (b₀ := μ ^ 2) (b₁ := -(2 * μ))
      (b₂ := 1) (b₃ := 0) (b₄ := 0) fun y _ => by nlinarith [sq_nonneg (y - μ)]
    rw [c2]; linarith
  have pop : cum₂ Δ u ≤ Δ ^ 2 / 4 := by
    have := mean_poly_le (u := u) hΔ (a₀ := 0) (a₁ := 0) (a₂ := 1) (a₃ := 0) (a₄ := 0) (b₀ := 0) (b₁ := Δ)
      (b₂ := 0) (b₃ := 0) (b₄ := 0) fun y hy => by nlinarith [mul_nonneg hy.1 (sub_nonneg.mpr hy.2)]
    have h : mean Δ 2 u ≤ Δ * μ := by linarith
    unfold cum₂; rw [← hμ]; nlinarith [sq_nonneg (μ - Δ / 2)]
  have v1 : cum₂ Δ u ≤ 1 / u ^ 2 := by
    rw [cum₂_eq hΔ hu]
    have : 0 ≤ Δ ^ 2 * exp (-(u * Δ)) / (1 - exp (-(u * Δ))) ^ 2 := by positivity
    linarith
  have c3 : cum₃ Δ u = -μ ^ 3 + 3 * μ ^ 2 * mean Δ 1 u + -(3 * μ) * mean Δ 2 u + 1 * mean Δ 3 u + 0 * mean Δ 4 u := by
    unfold cum₃; rw [← hμ]; ring
  have c4 : cum₄ Δ u + 3 * cum₂ Δ u ^ 2 = μ ^ 4 + -(4 * μ ^ 3) * mean Δ 1 u + 6 * μ ^ 2 * mean Δ 2 u +
      -(4 * μ) * mean Δ 3 u + 1 * mean Δ 4 u := by
    unfold cum₄ cum₂; rw [← hμ]; ring
  have cube (y : ℝ) (hy : y ∈ Icc 0 Δ) : |(y - μ) ^ 3| ≤ Δ * (y - μ) ^ 2 := by
    rw [pow_succ, abs_mul, abs_of_nonneg (sq_nonneg _), mul_comm]
    exact mul_le_mul_of_nonneg_right (dist y hy) (sq_nonneg _)
  have three : |cum₃ Δ u| ≤ Δ * cum₂ Δ u := by
    rw [abs_le]
    constructor
    · have := mean_poly_le (u := u) hΔ (a₀ := -(Δ * μ ^ 2)) (a₁ := Δ * (2 * μ)) (a₂ := -Δ) (a₃ := 0) (a₄ := 0)
        (b₀ := -μ ^ 3) (b₁ := 3 * μ ^ 2) (b₂ := -(3 * μ)) (b₃ := 1) (b₄ := 0) fun y hy => by
          have := (abs_le.mp (cube y hy)).1; nlinarith
      rw [c3, c2]; linarith
    · have := mean_poly_le (u := u) hΔ (b₀ := Δ * μ ^ 2) (b₁ := -(Δ * (2 * μ))) (b₂ := Δ) (b₃ := 0) (b₄ := 0)
        (a₀ := -μ ^ 3) (a₁ := 3 * μ ^ 2) (a₂ := -(3 * μ)) (a₃ := 1) (a₄ := 0) fun y hy => by
          have := (abs_le.mp (cube y hy)).2; nlinarith
      rw [c3, c2]; linarith
  have hμ3 : μ ^ 3 ≤ 1 / u ^ 3 := by
    have := pow_le_pow_left₀ m0 (b1.trans_eq (one_div u).symm) 3; rwa [div_pow, one_pow] at this
  have hμ4 : μ ^ 4 ≤ 1 / u ^ 4 := by
    have := pow_le_pow_left₀ m0 (b1.trans_eq (one_div u).symm) 4; rwa [div_pow, one_pow] at this
  have three' : |cum₃ Δ u| ≤ 28 / u ^ 3 := by
    have e : 28 / u ^ 3 = 6 / u ^ 3 + 22 * (1 / u ^ 3) := by ring
    have p : 0 ≤ 1 / u ^ 3 := by positivity
    rw [abs_le]
    constructor
    · have := mean_poly_le (u := u) hΔ (a₀ := -μ ^ 3) (a₁ := 0) (a₂ := 0) (a₃ := 0) (a₄ := 0)
        (b₀ := -μ ^ 3) (b₁ := 3 * μ ^ 2) (b₂ := -(3 * μ)) (b₃ := 1) (b₄ := 0) fun y hy => by
          have h1 : 0 ≤ y * ((y - 3 / 2 * μ) ^ 2 + 3 / 4 * μ ^ 2) := mul_nonneg hy.1 (by positivity)
          nlinarith
      have q : 28 / u ^ 3 = 28 * (1 / u ^ 3) := by ring
      rw [c3]; linarith
    · have := mean_poly_le (u := u) hΔ (b₀ := 0) (b₁ := 0) (b₂ := 0) (b₃ := 1) (b₄ := 0)
        (a₀ := -μ ^ 3) (a₁ := 3 * μ ^ 2) (a₂ := -(3 * μ)) (a₃ := 1) (a₄ := 0) fun y hy => by
          have h1 : 0 ≤ μ * ((y - μ / 2) ^ 2 * 3 + μ ^ 2 / 4) := mul_nonneg m0 (by positivity)
          nlinarith
      rw [c3]; linarith
  have four0 : 0 ≤ cum₄ Δ u + 3 * cum₂ Δ u ^ 2 := by
    have := mean_poly_le (u := u) hΔ (a₀ := 0) (a₁ := 0) (a₂ := 0) (a₃ := 0) (a₄ := 0) (b₀ := μ ^ 4)
      (b₁ := -(4 * μ ^ 3)) (b₂ := 6 * μ ^ 2) (b₃ := -(4 * μ)) (b₄ := 1) fun y _ => by
        have : 0 ≤ (y - μ) ^ 4 := by positivity
        nlinarith
    rw [c4]; linarith
  have four1 : cum₄ Δ u + 3 * cum₂ Δ u ^ 2 ≤ Δ ^ 2 * cum₂ Δ u := by
    have := mean_poly_le (u := u) hΔ (a₀ := μ ^ 4) (a₁ := -(4 * μ ^ 3)) (a₂ := 6 * μ ^ 2) (a₃ := -(4 * μ)) (a₄ := 1)
      (b₀ := Δ ^ 2 * μ ^ 2) (b₁ := -(Δ ^ 2 * (2 * μ))) (b₂ := Δ ^ 2) (b₃ := 0) (b₄ := 0) fun y hy => by
        have h1 : (y - μ) ^ 2 ≤ Δ ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (dist y hy) 2
        nlinarith [mul_le_mul_of_nonneg_right h1 (sq_nonneg (y - μ))]
    rw [c4, c2]; linarith
  have four2 : cum₄ Δ u + 3 * cum₂ Δ u ^ 2 ≤ 72 / u ^ 4 := by
    have := mean_poly_le (u := u) hΔ (a₀ := μ ^ 4) (a₁ := -(4 * μ ^ 3)) (a₂ := 6 * μ ^ 2) (a₃ := -(4 * μ)) (a₄ := 1)
      (b₀ := μ ^ 4) (b₁ := 0) (b₂ := 0) (b₃ := 0) (b₄ := 1) fun y hy => by
        have h1 : 0 ≤ y * μ * ((2 * μ - 3 / 2 * y) ^ 2 + 7 / 4 * y ^ 2) :=
          mul_nonneg (mul_nonneg hy.1 m0) (by positivity)
        nlinarith
    have e : 72 / u ^ 4 = 24 / u ^ 4 + 48 * (1 / u ^ 4) := by ring
    have p : 0 ≤ 1 / u ^ 4 := by positivity
    rw [c4]; linarith
  have s2 : 0 ≤ cum₂ Δ u ^ 2 := by positivity
  have s3 : 0 ≤ Δ ^ 2 * cum₂ Δ u := by positivity
  have s4 : 0 ≤ 72 / u ^ 4 := by positivity
  exact ⟨⟨m0, m1, b1.trans_eq (one_div u).symm⟩, ⟨n2, v1, pop⟩, ⟨three, three'⟩,
    ⟨abs_le.mpr ⟨by linarith, by linarith⟩, abs_le.mpr ⟨by linarith, by linarith⟩⟩⟩

#print axioms cumulant_bounds

end Surpyval.FrailtyCumulants
