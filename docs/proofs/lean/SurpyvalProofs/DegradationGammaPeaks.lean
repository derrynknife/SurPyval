import SurpyvalProofs.DegradationGammaCover

/-!
# The gamma process with one covariate can have two peaks

Theorem 2 (b) of `degradation_joint.rst`. The page shows it by a computation. Here the data are the increments 1, 4 and 1
over the times 1, 6000 and 1 at the stresses -1, 0 and 1. They look the same from both sides, so `-g` is as good as `g`; and
no best answer has `g = 0`. So there are two best answers, one on each side of the lower ones at `g = 0`.
-/

open Filter Topology Set Matrix Real ProbabilityTheory

namespace Surpyval.DegradationGammaPeaks

open Surpyval.DegradationGammaShape Surpyval.DegradationWiener Surpyval.DegradationGamma Surpyval.DegradationGammaCover
open Surpyval.DegradationWienerExists Surpyval.DegradationGammaExists Surpyval.DegradationGammaBest

/-- The increments. -/
def yTwo : Fin 3 → ℝ := ![1, 4, 1]
/-- The times. -/
def tTwo : Fin 3 → ℝ := ![1, 6000, 1]
/-- The stresses. -/
def zTwo : Fin 3 → Fin 1 → ℝ := ![![-1], ![0], ![1]]

lemma tTwo_pos : ∀ j, 0 < tTwo j := by intro j; fin_cases j <;> simp [tTwo]
lemma yTwo_pos : ∀ j, 0 < yTwo j := by intro j; fin_cases j <;> simp [yTwo]

lemma clock_zero (g : Fin 1 → ℝ) : onClock tTwo zTwo g 0 = exp (-g 0) := by simp [onClock, tTwo, zTwo, dotProduct]
lemma clock_one (g : Fin 1 → ℝ) : onClock tTwo zTwo g 1 = 6000 := by simp [onClock, tTwo, zTwo, dotProduct]
lemma clock_two (g : Fin 1 → ℝ) : onClock tTwo zTwo g 2 = exp (g 0) := by simp [onClock, tTwo, zTwo, dotProduct]

/-- The data look the same from both sides. -/
lemma two_same (d α β : ℝ) (g : Fin 1 → ℝ) :
    gammaLogLik yTwo tTwo zTwo d α β (-g) = gammaLogLik yTwo tTwo zTwo d α β g := by
  unfold gammaLogLik
  rw [zeros_empty yTwo_pos, above_univ yTwo_pos]
  simp only [Fin.sum_univ_three, shape, clock_zero, clock_one, clock_two, Pi.neg_apply, neg_neg]
  have : yTwo 0 = yTwo 2 := by simp [yTwo]
  rw [this]; ring

/-- The cost written with the shapes `k j` themselves. -/
lemma cost_of_shapes {ι : Type*} [Fintype ι] [Nonempty ι] {q : ℕ} {y t : ι → ℝ} {z : ι → Fin q → ℝ} (ht : ∀ j, 0 < t j)
    (hy : ∀ j, 0 < y j) {K : ℝ} (hK : 0 < K) (g : Fin q → ℝ) :
    coverCost y t z (log K) g = (∑ j, (logG (K * share t z g j) - K * share t z g j * log (y j / total y))) - K * log K + K := by
  have hY : 0 < total y := Finset.sum_pos (fun j _ => hy j) Finset.univ_nonempty
  have hs : ∑ j, K * share t z g j = K := by rw [← Finset.mul_sum, share_sum ht, mul_one]
  have e : ∀ j, K * (share t z g j * log (share t z g j / (y j / total y))) + rho (log K + log (share t z g j))
      = logG (K * share t z g j) - K * share t z g j * log (y j / total y) - K * share t z g j * log K + K * share t z g j := by
    intro j
    have hp := share_pos (z := z) ht g j
    rw [← log_mul hK.ne' hp.ne']
    unfold rho
    rw [exp_log (mul_pos hK hp), log_div hp.ne' (div_pos (hy j) hY).ne', log_mul hK.ne' hp.ne']
    ring
  unfold coverCost gammaD entropy gammaR
  rw [exp_log hK, Finset.mul_sum, ← Finset.sum_add_distrib, Finset.sum_congr rfl fun j _ => e j, Finset.sum_add_distrib,
    Finset.sum_sub_distrib, ← Finset.sum_mul, hs]

lemma logG_one : logG 1 = 0 := by simp [logG]
lemma logG_two : logG 2 = 0 := by simp [logG]

/-- `log Gamma (1 + k)` for a small `k`. -/
lemma logG_small {k : ℝ} (hk : 0 < k) (hk1 : k < 1) : -k ≤ logG k + log k ∧ logG k + log k ≤ 0 := by
  rw [← logG_step hk]
  constructor
  · have h := logG_convex.le_slope_of_hasDerivAt (x := 1) (y := k + 1) (by simp) (mem_Ioi.2 (by linarith)) (by linarith)
      (hasDerivAt_logG one_pos)
    rw [slope_def_field, logG_one, le_div_iff₀ (by linarith)] at h
    have h2 := DegradationGammaShape.gap_le one_pos
    unfold DegradationGammaShape.gap at h2
    rw [log_one] at h2
    nlinarith
  · have h := logG_convex.2 (mem_Ioi.2 one_pos) (mem_Ioi.2 two_pos) (show 0 ≤ 1 - k by linarith) hk.le (by ring)
    simp only [smul_eq_mul, logG_one, logG_two, mul_zero, add_zero, mul_one] at h
    rwa [show 1 - k + k * 2 = k + 1 by ring] at h

lemma total_two : total yTwo = 6 := by simp [total, yTwo, Fin.sum_univ_three]; norm_num

lemma allTime_two (g : Fin 1 → ℝ) : allTime tTwo zTwo g = exp (-g 0) + 6000 + exp (g 0) := by
  unfold allTime; rw [Fin.sum_univ_three, clock_zero, clock_one, clock_two]

/-- A lower cost off `g = 0`: the shapes `8`, `1` and nearly none. -/
lemma two_low : coverCost yTwo tTwo zTwo (log (9 + 1 / 562500)) (fun _ => log 750)
    ≤ log 5040 - log (1 / 562500) + 8 * log (3 / 2) + log 6 + 1 / 1000 - 9 * log 9 + 9 := by
  have hT : allTime tTwo zTwo (fun _ => log 750) = 750 + 6000 + 1 / 750 := by
    rw [allTime_two, Real.exp_neg, exp_log (by norm_num)]; norm_num
  have s0 : (9 + 1 / 562500) * share tTwo zTwo (fun _ => log 750) 0 = 1 / 562500 := by
    unfold share; rw [hT, clock_zero, Real.exp_neg, exp_log (by norm_num)]; norm_num
  have s1 : (9 + 1 / 562500) * share tTwo zTwo (fun _ => log 750) 1 = 8 := by
    unfold share; rw [hT, clock_one]; norm_num
  have s2 : (9 + 1 / 562500) * share tTwo zTwo (fun _ => log 750) 2 = 1 := by
    unfold share; rw [hT, clock_two, exp_log (by norm_num)]; norm_num
  rw [cost_of_shapes tTwo_pos yTwo_pos (by norm_num), Fin.sum_univ_three, s0, s1, s2, total_two]
  have y0 : yTwo 0 / 6 = 6⁻¹ := by simp [yTwo]
  have y1 : yTwo 1 / 6 = (3 / 2)⁻¹ := by simp [yTwo]; norm_num
  have y2 : yTwo 2 / 6 = 6⁻¹ := by simp [yTwo]
  rw [y0, y1, y2, log_inv, log_inv, logG_one]
  have h8 : logG 8 = log 5040 := by
    unfold logG
    rw [show (8 : ℝ) = (7 : ℕ) + 1 by norm_num, Gamma_nat_eq_factorial]
    norm_num [Nat.factorial]
  have hsm := (logG_small (k := 1 / 562500) (by norm_num) (by norm_num)).2
  have h6 : log 6 ≤ 5 := by linarith [log_le_sub_one_of_pos (show (0 : ℝ) < 6 by norm_num)]
  have h9 : 9 * log 9 - 9 ≤ (9 + 1 / 562500) * log (9 + 1 / 562500) - (9 + 1 / 562500) := by
    have h := log_le_log (by norm_num) (show (9 : ℝ) ≤ 9 + 1 / 562500 by norm_num)
    have h1 : 1 ≤ log 9 := by
      rw [le_log_iff_exp_le (by norm_num)]; linarith [exp_one_lt_d9]
    nlinarith
  rw [h8]
  linarith

/-- The cost at `g = 0` at the shapes `6` and two of 1/1000. -/
lemma two_high_at : log 120 - 2 * log (1 / 1000) + 6 * log (3 / 2) - 6 * log 6 + 6 - 1 / 100
    ≤ coverCost yTwo tTwo zTwo (log (6 + 1 / 500)) 0 := by
  have hT : allTime tTwo zTwo 0 = 6002 := by rw [allTime_two]; simp; norm_num
  have s0 : (6 + 1 / 500) * share tTwo zTwo 0 0 = 1 / 1000 := by unfold share; rw [hT, clock_zero]; simp; norm_num
  have s1 : (6 + 1 / 500) * share tTwo zTwo 0 1 = 6 := by unfold share; rw [hT, clock_one]; norm_num
  have s2 : (6 + 1 / 500) * share tTwo zTwo 0 2 = 1 / 1000 := by unfold share; rw [hT, clock_two]; simp; norm_num
  rw [cost_of_shapes tTwo_pos yTwo_pos (by norm_num), Fin.sum_univ_three, s0, s1, s2, total_two]
  have y0 : yTwo 0 / 6 = 6⁻¹ := by simp [yTwo]
  have y1 : yTwo 1 / 6 = (3 / 2)⁻¹ := by simp [yTwo]; norm_num
  have y2 : yTwo 2 / 6 = 6⁻¹ := by simp [yTwo]
  rw [y0, y1, y2, log_inv, log_inv]
  have h6 : logG 6 = log 120 := by
    unfold logG
    rw [show (6 : ℝ) = (5 : ℕ) + 1 by norm_num, Gamma_nat_eq_factorial]
    norm_num [Nat.factorial]
  have hsm := (logG_small (k := 1 / 1000) (by norm_num) (by norm_num)).1
  have l6 : 0 ≤ log 6 := log_nonneg (by norm_num)
  have hK : (6 + 1 / 500) * log (6 + 1 / 500) - (6 + 1 / 500) ≤ 6 * log 6 - 6 + 1 / 200 := by
    have h1 : log (6 + 1 / 500) ≤ log 6 + 1 / 3000 := by
      have := log_le_sub_one_of_pos (show (0 : ℝ) < (6 + 1 / 500) / 6 by norm_num)
      rw [log_div (by norm_num) (by norm_num)] at this
      linarith
    have h2 : log 6 ≤ 2 := by
      rw [log_le_iff_le_exp (by norm_num)]
      have := exp_one_gt_d9
      have e : exp 2 = exp 1 * exp 1 := by rw [← Real.exp_add]; norm_num
      rw [e]; nlinarith
    nlinarith
  rw [h6]
  linarith

lemma log_1000_lt : log 1000 < 7 := by
  have h1 : log 1000 ≤ log 1024 := log_le_log (by norm_num) (by norm_num)
  have h2 : log 1024 = 10 * log 2 := by rw [show (1024 : ℝ) = 2 ^ 10 by norm_num, log_pow]; norm_num
  linarith [log_two_lt_d9]

/-- At `g = 0` the cost is nowhere much lower than there. -/
lemma two_high (κ : ℝ) : coverCost yTwo tTwo zTwo (log (6 + 1 / 500)) 0 - 3 / 100 ≤ coverCost yTwo tTwo zTwo κ 0 := by
  set κ₀ := log (6 + 1 / 500) with hκ₀
  have hT : allTime tTwo zTwo 0 = 6002 := by rw [allTime_two]; simp; norm_num
  have p0 : share tTwo zTwo 0 0 = 1 / 6002 := by unfold share; rw [hT, clock_zero]; simp
  have p1 : share tTwo zTwo 0 1 = 6000 / 6002 := by unfold share; rw [hT, clock_one]
  have p2 : share tTwo zTwo 0 2 = 1 / 6002 := by unfold share; rw [hT, clock_two]; simp
  have v0 : κ₀ + log (share tTwo zTwo 0 0) = log (1 / 1000) := by
    rw [p0, hκ₀, ← log_mul (by norm_num) (by norm_num)]; norm_num
  have v1 : κ₀ + log (share tTwo zTwo 0 1) = log 6 := by
    rw [p1, hκ₀, ← log_mul (by norm_num) (by norm_num)]; norm_num
  have v2 : κ₀ + log (share tTwo zTwo 0 2) = log (1 / 1000) := by
    rw [p2, hκ₀, ← log_mul (by norm_num) (by norm_num)]; norm_num
  -- the slope of the part of the shapes
  let b := -(rhoSlope (log 6) + 2 * rhoSlope (log (1 / 1000)))
  have hb : 248 / 100 ≤ b ∧ b ≤ 253 / 100 := by
    have a1 : rhoSlope (log 6) = -(6 * DegradationGammaShape.gap 6) := by rw [rhoSlope_eq, exp_log (by norm_num)]
    have a2 : rhoSlope (log (1 / 1000)) = -(1 / 1000 * DegradationGammaShape.gap (1 / 1000)) := by
      rw [rhoSlope_eq, exp_log (by norm_num)]
    have b1 := mul_gap_gt (show (0 : ℝ) < 6 by norm_num)
    have b2 : 6 * DegradationGammaShape.gap 6 ≤ 53 / 100 := by
      have := DegradationGammaShape.gap_lt (show (0 : ℝ) < 6 by norm_num)
      unfold cap at this
      norm_num at this
      linarith
    have b3 := mul_gap_lt (show (0 : ℝ) < 1 / 1000 by norm_num)
    have b4 : 99 / 100 ≤ 1 / 1000 * DegradationGammaShape.gap (1 / 1000) := by
      have h1 := psi_le_log (show (0 : ℝ) < 1 / 1000 + 1 by norm_num)
      rw [psi_step (by norm_num)] at h1
      have h2 := log_le_sub_one_of_pos (show (0 : ℝ) < 1 / 1000 + 1 by norm_num)
      have h3 : log (1 / 1000) = -log 1000 := by rw [one_div, log_inv]
      unfold DegradationGammaShape.gap
      rw [h3]
      have := log_1000_lt
      norm_num at h1 h2 ⊢
      linarith
    simp only [b]
    rw [a1, a2]
    constructor <;> linarith
  -- the relative entropy
  let a := exp κ₀ * gammaD yTwo tTwo zTwo 0
  have ha : 23 / 10 ≤ a ∧ a ≤ 25 / 10 := by
    have e : a = 1 / 1000 * log (3 / 3001) * 2 + 6 * log (4500 / 3001) := by
      simp only [a]
      unfold gammaD entropy
      rw [Fin.sum_univ_three, p0, p1, p2, total_two, hκ₀, exp_log (by norm_num)]
      have y0 : yTwo 0 / 6 = 1 / 6 := by simp [yTwo]
      have y1 : yTwo 1 / 6 = 2 / 3 := by simp [yTwo]; norm_num
      have y2 : yTwo 2 / 6 = 1 / 6 := by simp [yTwo]
      beta_reduce
      rw [y0, y1, y2]
      norm_num
      ring
    have c1 : -7 ≤ log (3 / 3001) ∧ log (3 / 3001) ≤ 0 := by
      constructor
      · have h : (3 : ℝ) / 3001 = (3001 / 3)⁻¹ := by norm_num
        rw [h, log_inv]
        have h1 : log (3001 / 3) ≤ log 1024 := log_le_log (by norm_num) (by norm_num)
        have h2 : log 1024 = 10 * log 2 := by rw [show (1024 : ℝ) = 2 ^ 10 by norm_num, log_pow]; norm_num
        linarith [log_two_lt_d9]
      · exact log_nonpos (by norm_num) (by norm_num)
    have c2 : 39 / 100 ≤ log (4500 / 3001) ∧ log (4500 / 3001) ≤ 41 / 100 := by
      constructor
      · -- `(4500/3001) ^ 12 > 2 ^ 7`, less `4 / 1000`
        have h1 : log (2 ^ 7 : ℝ) ≤ log ((4500 / 3001) ^ 12) := log_le_log (by norm_num) (by norm_num)
        rw [log_pow, log_pow] at h1
        push_cast at h1
        linarith [log_two_gt_d9]
      · have h1 : log ((4500 / 3001) ^ 5 : ℝ) ≤ log (2 ^ 3 * (96 / 100)) := log_le_log (by norm_num) (by norm_num)
        rw [log_pow, log_mul (by norm_num) (by norm_num), log_pow] at h1
        push_cast at h1
        have h2 := log_le_sub_one_of_pos (show (0 : ℝ) < 96 / 100 by norm_num)
        linarith [log_two_lt_d9]
    rw [e]
    constructor <;> linarith [c1.1, c1.2, c2.1, c2.2]
  -- the tangent
  have tangent : ∀ v w, rho v + rhoSlope v * (w - v) ≤ rho w := by
    intro v w
    rcases lt_trichotomy v w with h | h | h
    · have := gamma_rho_convex.convexOn.le_slope_of_hasDerivAt (mem_univ v) (mem_univ w) h (gamma_rho_hasDerivAt v)
      rw [slope_def_field, le_div_iff₀ (sub_pos.2 h)] at this
      linarith
    · subst h; simp
    · have := gamma_rho_convex.convexOn.slope_le_of_hasDerivAt (mem_univ w) (mem_univ v) h (gamma_rho_hasDerivAt v)
      rw [slope_def_field, div_le_iff₀ (sub_pos.2 h)] at this
      linarith
  have hR : gammaR tTwo zTwo (κ₀, 0) - b * (κ - κ₀) ≤ gammaR tTwo zTwo (κ, 0) := by
    unfold gammaR
    simp only [Fin.sum_univ_three, v0, v1, v2]
    have t0 := tangent (log (1 / 1000)) (κ + log (share tTwo zTwo 0 0))
    have t1 := tangent (log 6) (κ + log (share tTwo zTwo 0 1))
    have t2 := tangent (log (1 / 1000)) (κ + log (share tTwo zTwo 0 2))
    have d0 : κ + log (share tTwo zTwo 0 0) - log (1 / 1000) = κ - κ₀ := by rw [← v0]; ring
    have d1 : κ + log (share tTwo zTwo 0 1) - log 6 = κ - κ₀ := by rw [← v1]; ring
    have d2 : κ + log (share tTwo zTwo 0 2) - log (1 / 1000) = κ - κ₀ := by rw [← v2]; ring
    rw [d0] at t0
    rw [d1] at t1
    rw [d2] at t2
    simp only [b]
    linarith
  have hD : exp κ * gammaD yTwo tTwo zTwo 0 = a * exp (κ - κ₀) := by
    simp only [a]; rw [mul_right_comm, ← Real.exp_add]; congr 2; ring
  have ha0 : 0 < a := by linarith [ha.1]
  have hb0 : 0 < b := by linarith [hb.1]
  -- the least of `a e^s - b s` is at least `a - (a - b)^2 / a`
  have h1 := log_le_sub_one_of_pos (show 0 < a * exp (κ - κ₀) / b by positivity)
  have h2 := log_le_sub_one_of_pos (show 0 < b / a by positivity)
  rw [log_div (by positivity) hb0.ne', log_mul ha0.ne' (exp_pos _).ne', log_exp] at h1
  rw [log_div hb0.ne' ha0.ne'] at h2
  have h3 := mul_le_mul_of_nonneg_left h1 hb0.le
  have h4 := mul_le_mul_of_nonneg_left h2 hb0.le
  have e3 : b * (a * exp (κ - κ₀) / b - 1) = a * exp (κ - κ₀) - b := by field_simp
  rw [e3] at h3
  have h5 : b * (b / a - 1) ≤ b - a + 3 / 100 := by
    have : b * (b / a - 1) = (b * b - b * a) / a := by field_simp
    rw [this, div_le_iff₀ ha0]
    nlinarith [ha.1, ha.2, hb.1, hb.2, mul_nonneg (sub_nonneg.2 ha.1) (sub_nonneg.2 hb.2),
      mul_nonneg (sub_nonneg.2 ha.2) (sub_nonneg.2 hb.1), mul_nonneg (sub_nonneg.2 ha.1) (sub_nonneg.2 ha.2),
      mul_nonneg (sub_nonneg.2 hb.1) (sub_nonneg.2 hb.2)]
  unfold coverCost
  rw [hD]
  have ea : exp κ₀ * gammaD yTwo tTwo zTwo 0 = a := rfl
  rw [ea]
  linarith

/-- So `g = 0` is lower than somewhere else. -/
lemma two_not_flat (κ : ℝ) : coverCost yTwo tTwo zTwo (log (9 + 1 / 562500)) (fun _ => log 750)
    < coverCost yTwo tTwo zTwo κ 0 := by
  have h1 := two_low
  have h2 := two_high_at
  have h3 := two_high κ
  have num : 31 / 10 < log (729 / 28) := by
    rw [lt_log_iff_exp_lt (by norm_num)]
    have h : exp (31 / 10) ^ 10 < (729 / 28 : ℝ) ^ 10 := by
      rw [← Real.exp_natCast_mul]
      have : ((10 : ℕ) : ℝ) * (31 / 10) = (31 : ℕ) * 1 := by norm_num
      rw [this, Real.exp_natCast_mul]
      calc exp 1 ^ 31 < 2.7182818286 ^ 31 := pow_lt_pow_left₀ exp_one_lt_d9 (exp_pos _).le (by norm_num)
        _ < _ := by norm_num
    exact lt_of_pow_lt_pow_left₀ 10 (by norm_num) h
  have e : (log 120 - 2 * log (1 / 1000) + 6 * log (3 / 2) - 6 * log 6)
      - (log 5040 - log (1 / 562500) + 8 * log (3 / 2) + log 6 - 9 * log 9) = log (729 / 28) := by
    have a2 := (by norm_num : (0 : ℝ) < 2).ne'
    have a3 := (by norm_num : (0 : ℝ) < 3).ne'
    have a5 := (by norm_num : (0 : ℝ) < 5).ne'
    have a7 := (by norm_num : (0 : ℝ) < 7).ne'
    have l1 : log 120 = 3 * log 2 + log 3 + log 5 := by
      rw [show (120 : ℝ) = 2 ^ 3 * 3 * 5 by norm_num, log_mul (by norm_num) a5, log_mul (by norm_num) a3, log_pow]; norm_num
    have l2 : log (1 / 1000) = -(3 * log 2 + 3 * log 5) := by
      rw [one_div, log_inv, show (1000 : ℝ) = 2 ^ 3 * 5 ^ 3 by norm_num, log_mul (by norm_num) (by norm_num), log_pow, log_pow]
      norm_num
    have l3 : log (3 / 2) = log 3 - log 2 := log_div a3 a2
    have l4 : log 6 = log 2 + log 3 := by rw [show (6 : ℝ) = 2 * 3 by norm_num, log_mul a2 a3]
    have l5 : log 5040 = 4 * log 2 + 2 * log 3 + log 5 + log 7 := by
      rw [show (5040 : ℝ) = 2 ^ 4 * 3 ^ 2 * 5 * 7 by norm_num, log_mul (by norm_num) a7, log_mul (by norm_num) a5,
        log_mul (by norm_num) (by norm_num), log_pow, log_pow]; norm_num
    have l6 : log (1 / 562500) = -(2 * log 2 + 2 * log 3 + 6 * log 5) := by
      rw [one_div, log_inv, show (562500 : ℝ) = 2 ^ 2 * 3 ^ 2 * 5 ^ 6 by norm_num, log_mul (by norm_num) (by norm_num),
        log_mul (by norm_num) (by norm_num), log_pow, log_pow, log_pow]; norm_num
    have l7 : log 9 = 2 * log 3 := by rw [show (9 : ℝ) = 3 ^ 2 by norm_num, log_pow]; norm_num
    have l8 : log (729 / 28) = 6 * log 3 - 2 * log 2 - log 7 := by
      rw [log_div (by norm_num) (by norm_num), show (729 : ℝ) = 3 ^ 6 by norm_num, show (28 : ℝ) = 2 ^ 2 * 7 by norm_num,
        log_mul (by norm_num) a7, log_pow, log_pow]; push_cast; ring
    rw [l1, l2, l3, l4, l5, l6, l7, l8]; ring
  linarith

/-- **Theorem 2 (b)** of degradation_joint.rst. With one covariate there can be more than one peak: on the increments 1, 4
and 1 over the times 1, 6000 and 1 at the stresses -1, 0 and 1 there are two best answers, one with `g > 0` and one with
`g < 0`, and every answer with `g = 0`, which lie between them, is worse. -/
theorem gamma_two_peaks {d : ℝ} (hd : 0 < d) : ∃ α β : ℝ, ∃ g : Fin 1 → ℝ, 0 < g 0 ∧
    IsGammaBest yTwo tTwo zTwo d α β g ∧ IsGammaBest yTwo tTwo zTwo d α β (-g) ∧
    ∀ α' β' g', 0 < α' → 0 < β' → g' 0 = 0 →
      gammaLogLik yTwo tTwo zTwo d α' β' g' < gammaLogLik yTwo tTwo zTwo d α β g := by
  have hz : Spans zTwo := by
    intro c e h
    have h0 := h 0
    have h1 := h 1
    simp [zTwo, dotProduct] at h0 h1
    refine ⟨h1, ?_⟩
    ext i
    fin_cases i
    simp; linarith
  have hn : ¬NoiseFree yTwo tTwo zTwo d := by
    rintro ⟨w, g, h, -⟩
    have h0 := h 0 (yTwo_pos 0)
    have h1 := h 1 (yTwo_pos 1)
    have h2 := h 2 (yTwo_pos 2)
    simp [zTwo, dotProduct, tTwo, yTwo] at h0 h1 h2
    have e0 : w = g 0 := by linarith
    have e1 : w = 0 := by linarith
    rw [e1, exp_zero] at h1
    norm_num at h1
  have hs : ¬Standstill yTwo zTwo := by
    rintro ⟨_, _, _, _, j, hj, _⟩; exact hj (yTwo_pos j)
  obtain ⟨α, β, g, hα, hβ, hb⟩ := (gamma_best_iff tTwo_pos ⟨0, yTwo_pos 0⟩ hd hz).2 ⟨hn, hs⟩
  -- every answer at `g = 0` is worse than some answer
  have worse : ∀ α' β' g', 0 < α' → 0 < β' → g' 0 = 0 →
      gammaLogLik yTwo tTwo zTwo d α' β' g' < gammaLogLik yTwo tTwo zTwo d α β g := by
    intro α' β' g' hα' hβ' hg'
    have e : g' = 0 := by ext i; fin_cases i; exact hg'
    subst e
    let G : Fin 1 → ℝ := fun _ => log 750
    have hT := allTime_pos (s := zTwo) tTwo_pos G
    let A := (9 + 1 / 562500) / allTime tTwo zTwo G
    have hA : 0 < A := by positivity
    have hAT : A * allTime tTwo zTwo G = 9 + 1 / 562500 := div_mul_cancel₀ _ hT.ne'
    have h1 := (gamma_cover_cost tTwo_pos yTwo_pos hd hα' (0 : Fin 1 → ℝ) (z := zTwo)).1 β' hβ'
    have h2 := (gamma_cover_cost tTwo_pos yTwo_pos hd hA G (z := zTwo)).2
    rw [hAT] at h2
    have h3 := two_not_flat (log (α' * allTime tTwo zTwo 0))
    have h4 := hb A ((9 + 1 / 562500) / total yTwo) G hA (by rw [total_two]; norm_num)
    linarith
  have hne : g 0 ≠ 0 := fun h => lt_irrefl _ (worse α β g hα hβ h)
  have mirror : IsGammaBest yTwo tTwo zTwo d α β (-g) := ⟨hα, hβ, fun a b c h1 h2 => by rw [two_same]; exact hb a b c h1 h2⟩
  rcases lt_or_gt_of_ne hne with h | h
  · refine ⟨α, β, -g, by simpa using h, mirror, by rw [neg_neg]; exact ⟨hα, hβ, hb⟩, ?_⟩
    intro a b c h1 h2 h3
    rw [two_same]; exact worse a b c h1 h2 h3
  · exact ⟨α, β, g, h, ⟨hα, hβ, hb⟩, mirror, worse⟩

end Surpyval.DegradationGammaPeaks

#print axioms Surpyval.DegradationGammaPeaks.gamma_two_peaks
