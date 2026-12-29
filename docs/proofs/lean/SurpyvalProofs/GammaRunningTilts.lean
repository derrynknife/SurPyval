import SurpyvalProofs.GammaRunningShare
import SurpyvalProofs.GammaRunningBound

/-!
# Theorem 19: the inequality of Lemma 8 holds for every shape and every direction

`tilted_large`: shapes from 2 on, without a computation over boxes; with `tilted_small` for shapes up to 2, `tilted`. So the log-likelihood of a Gamma with exact failures, one at least, and units still running, with any weights, has at most one point with no slope, and it is the best answer: `gamma_one_peak` (Theorem 19 of
`docs/proofs/gamma_beta_gompertz.rst`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaRunningTilts

open GammaDirectLaw GammaDirectDigamma GammaDirectScale GammaBetaGompertzExists GammaDirectLik GammaBetaGompertzTilts GammaRunningCurve GammaRunningShare GammaRunningSmall GammaRunningRest GammaRunningBound

variable (κ : ℝ)

/-- What is left of (ii) beside the square and `Rz`, for `α = a / k`, `λ = l / k²` and `s = g / k`. -/
noncomputable def left (a l g y : ℝ) : ℝ := G y + G1 y + G y * G1 y - a * G y - l - 2 * g * G1 y

/-- The difference of the two sides of (ii), times `k²` and the chance: `Rz`, and the density times a square and `left`. -/
theorem difference (a l g z : ℝ) : exp κ ^ 2 * Fz κ z * (condMean (exp κ) (exp z) (tiltE (exp κ) (g / exp κ) (a / exp κ) (l / exp κ ^ 2)) - condVar (exp κ) (exp z) fun x => log x - g / exp κ * x) =
    Rz κ a z + dn κ z * (Mz κ z / Fz κ z * (G (z - κ) - g + rv κ z) ^ 2 + left a l g (z - κ)) := by
  have hk := exp_pos κ
  have hF := F_pos κ z; have hM := M_pos κ z
  have i1 := (small_one κ).int; have it := (small_time κ).int; have ia := (small_age κ).int
  have itt := (small_time κ).mul_int (small_time κ); have ita := (small_time κ).mul_int (small_age κ); have iaa := (small_age κ).mul_int (small_age κ)
  set s := g / exp κ with hs
  set m := condMean (exp κ) (exp z) (fun x => log x - s * x) with hm
  have m1 : m = (Lz κ z - s * (exp κ * Fz κ z + dn κ z)) / Fz κ z := by
    rw [hm, mean_eq, ← tail_age]
    congr 1
    unfold tail Lz tail
    rw [← integral_const_mul, ← integral_sub it.integrableOn (ia.const_mul s).integrableOn]
    refine setIntegral_congr_fun measurableSet_Ioi fun τ _ => ?_
    simp only [log_exp]; ring
  have m2 : condVar (exp κ) (exp z) (fun x => log x - s * x) =
      (L2z κ z + s ^ 2 * ((exp κ + 1) * (exp κ * Fz κ z + dn κ z) + exp z * dn κ z) + m ^ 2 * Fz κ z - 2 * s * (exp κ * Lz κ z + Fz κ z + z * dn κ z) - 2 * m * Lz κ z
        + 2 * m * s * (exp κ * Fz κ z + dn κ z)) / Fz κ z := by
    unfold condVar; rw [← hm, mean_eq, ← tail_age_square, ← tail_time_age, ← tail_age]
    congr 1
    have j1 := lin_int itt iaa 1 (s ^ 2)
    have j2 := lin_int i1 ita (m ^ 2) (-(2 * s))
    have j3 := lin_int it ia (-(2 * m)) (2 * m * s)
    have e : (fun τ => ((fun x => log x - s * x) (exp τ) - m) ^ 2) = fun τ => 1 * (1 * (τ * τ) + s ^ 2 * (exp τ * exp τ)) + 1 * (1 * (m ^ 2 * 1 + -(2 * s) * (τ * exp τ)) + 1 * (-(2 * m) * τ + 2 * m * s * exp τ)) := by
      funext τ; simp only [log_exp]; ring
    rw [e, tail_lin j1 (lin_int j2 j3 1 1), tail_lin itt iaa, tail_lin j2 j3, tail_lin i1 ita, tail_lin it ia]
    unfold L2z Fz Lz; ring
  have m3 : condMean (exp κ) (exp z) (tiltE (exp κ) s (a / exp κ) (l / exp κ ^ 2)) =
      ((dpsi κ - 2 * s + a / exp κ * psi (exp κ) + l / exp κ) * Fz κ z + (s ^ 2 - l / exp κ ^ 2) * (exp κ * Fz κ z + dn κ z) - a / exp κ * Lz κ z) / Fz κ z := by
    rw [mean_eq, ← tail_age]
    congr 1
    have e : (fun τ => tiltE (exp κ) s (a / exp κ) (l / exp κ ^ 2) (exp τ)) = fun τ => 1 * ((dpsi κ - 2 * s + a / exp κ * psi (exp κ) + l / exp κ) * 1 + (s ^ 2 - l / exp κ ^ 2) * exp τ) + -(a / exp κ) * τ := by
      funext τ; unfold tiltE dpsi; rw [log_exp]; field_simp; ring
    rw [e, tail_lin (lin_int i1 ia _ _) it, tail_lin i1 ia]
    unfold Fz Lz; ring
  rw [m3, m2, m1]
  have R1 := y_G (z - κ)
  have eQ : Qz κ z = (Vv κ z + G (z - κ) * Mz κ z + G1 (z - κ) * Fz κ z) / exp κ := by have := hk.ne'; unfold Vv; field_simp; ring
  have eL : Lz κ z = Qz κ z + z * Fz κ z := by unfold Qz; ring
  have d : dn κ z = Mz κ z - (exp κ - exp z) * Fz κ z := by unfold Mz; ring
  unfold Rz left rv
  rw [eL, eQ, d, hs]
  have hF' := hF.ne'; have hM' := hM.ne'; have hk' := hk.ne'
  clear * - hF' hM' hk'
  generalize G1 (z - κ) = g1 at *
  generalize G (z - κ) = q at *
  generalize dpsi κ = D at *
  generalize psi (exp κ) = p at *
  generalize L2z κ z = L2 at *
  generalize Vv κ z = V at *
  generalize Fz κ z = F at *
  generalize Mz κ z = M at *
  generalize exp z = X at *
  generalize exp κ = k at *
  field_simp
  ring

lemma square_form {M F w r : ℝ} (hF : F ≠ 0) (q : 2 * M - F ≠ 0) : M / F * w ^ 2 - (w - r) ^ 2 / 2 + M * r ^ 2 / (2 * M - F) = ((2 * M - F) * w + F * r) ^ 2 / (2 * F * (2 * M - F)) := by
  obtain ⟨D, hD⟩ : ∃ D, D = 2 * M - F := ⟨_, rfl⟩
  have hM : M = (D + F) / 2 := by linarith
  rw [← hD] at q ⊢
  rw [hM]; field_simp; ring

/-- With `left ≥ -(G - g)² / 2`, (ii) holds. -/
lemma second (hk : 2 ≤ exp κ) {a l g : ℝ} (a0 : 0 ≤ a) (a1 : a ≤ 1 / 2) (h : ∀ y, -((G y - g) ^ 2 / 2) ≤ left a l g y) (z : ℝ) :
    condVar (exp κ) (exp z) (fun x => log x - g / exp κ * x) ≤ condMean (exp κ) (exp z) (tiltE (exp κ) (g / exp κ) (a / exp κ) (l / exp κ ^ 2)) := by
  have D := difference κ a l g z
  have hF := F_pos κ z; have hd := dn_pos κ z
  have m := F_le_M κ (by linarith) z
  have R := R_enough κ a hk a0 a1 z
  have h := h (z - κ)
  set w := G (z - κ) - g + rv κ z with hw
  have e : (G (z - κ) - g) ^ 2 = (w - rv κ z) ^ 2 := by rw [hw]; ring
  rw [e] at h
  have q : 0 < 2 * Mz κ z - Fz κ z := by linarith
  have q' := q.ne'
  have hF' := hF.ne'
  have sq : Mz κ z / Fz κ z * w ^ 2 - (w - rv κ z) ^ 2 / 2 + need κ z = ((2 * Mz κ z - Fz κ z) * w + Fz κ z * rv κ z) ^ 2 / (2 * Fz κ z * (2 * Mz κ z - Fz κ z)) := by unfold need; exact square_form hF' q'
  have sq0 : 0 ≤ ((2 * Mz κ z - Fz κ z) * w + Fz κ z * rv κ z) ^ 2 / (2 * Fz κ z * (2 * Mz κ z - Fz κ z)) := by positivity
  have all : 0 ≤ Rz κ a z + dn κ z * (Mz κ z / Fz κ z * w ^ 2 + left a l g (z - κ)) := by
    have : 0 ≤ dn κ z * (Mz κ z / Fz κ z * w ^ 2 + left a l g (z - κ) + need κ z) := mul_nonneg hd.le (by linarith)
    linarith
  rw [← D] at all
  have := nonneg_of_mul_nonneg_right all (by positivity)
  linarith

/-- For every `g > 1/2` there is a `y₀` with `G(y₀) = g`. -/
lemma exists_place {g : ℝ} (hg : 1 / 2 < g) : ∃ y₀, G y₀ = g := by
  have low : g ≤ G (-g) := by
    have h := y_G (-g)
    have e := exp_pos (-g)
    have := G_pos (-g)
    nlinarith
  have up : G 2 ≤ g := by
    have := (closed (y := 2) (by norm_num)).1
    have e : (7 : ℝ) ≤ exp 2 := by
      have h := exp_one_gt_d9
      have : exp (2 : ℝ) = exp 1 ^ 2 := by rw [← exp_nat_mul]; norm_num
      rw [this]; nlinarith
    rw [this]
    refine le_trans ?_ hg.le
    rw [div_le_iff₀ (by linarith)]; linarith
  obtain ⟨y, -, hy⟩ := intermediate_value_Icc' (show -g ≤ 2 by linarith) continuous_G.continuousOn ⟨up, low⟩
  exact ⟨y, hy⟩

/-- **Theorem 19, part 2**: Lemma 8's conditions hold at every shape from 2 on, in every direction. -/
theorem tilted_large {k : ℝ} (h2 : 2 ≤ k) (s : ℝ) : Tilted k s := by
  have hk : 0 < k := by linarith
  obtain ⟨κ, rfl⟩ : ∃ κ, k = exp κ := ⟨log k, (exp_log hk).symm⟩
  have hk0 := hk.ne'
  obtain ⟨g, rfl⟩ : ∃ g, s = g / exp κ := ⟨s * exp κ, by field_simp⟩
  have sp : exp κ ^ 2 * deriv psi (exp κ) - exp κ > 1 / 2 := (spread_bounds hk).1
  rcases le_or_gt g (1 / 2) with hg | hg
  · -- small `s`, and those not above 0: `α = 0`, `λ = (2 g - 1) / k²`
    refine ⟨0 / exp κ, (2 * g - 1) / exp κ ^ 2, fun x hx => ?_, fun q hq => ?_⟩
    · have e : exp κ ^ 2 * tiltE (exp κ) (g / exp κ) (0 / exp κ) ((2 * g - 1) / exp κ ^ 2) x = exp κ ^ 2 * deriv psi (exp κ) - exp κ + (g - 1) ^ 2 * x := by unfold tiltE; field_simp; ring
      have : 0 < exp κ ^ 2 * tiltE (exp κ) (g / exp κ) (0 / exp κ) ((2 * g - 1) / exp κ ^ 2) x := by rw [e]; have := mul_nonneg (sq_nonneg (g - 1)) hx.le; linarith
      exact pos_of_mul_pos_right this (by positivity)
    · obtain ⟨z, rfl⟩ : ∃ z, q = exp z := ⟨log q, (exp_log hq).symm⟩
      refine second κ h2 le_rfl (by norm_num) (fun y => ?_) z
      have e : left 0 (2 * g - 1) g y = (1 + G1 y) * (1 + G y - 2 * g) := by unfold left; ring
      rw [e]
      have : 0 ≤ (1 + G1 y) * (1 + G y - 2 * g) := mul_nonneg (by linarith [G1_low y]) (by linarith [G_pos y])
      linarith [sq_nonneg (G y - g)]
  · -- the others: `G(y₀) = g`
    obtain ⟨y₀, rfl⟩ := exists_place hg
    have a0 := share_nonneg y₀
    have a1 := share_le_half y₀
    refine ⟨share y₀ / exp κ, (G y₀ ^ 2 - share y₀ * exp (-y₀)) / exp κ ^ 2, fun x hx => ?_, fun q hq => ?_⟩
    · obtain ⟨τ, rfl⟩ : ∃ τ, x = exp τ := ⟨log x, (exp_log hx).symm⟩
      have b := (beta_bounds hk).2
      have b0 := (beta_bounds hk).1
      have e : exp κ ^ 2 * tiltE (exp κ) (G y₀ / exp κ) (share y₀ / exp κ) ((G y₀ ^ 2 - share y₀ * exp (-y₀)) / exp κ ^ 2) (exp τ) =
          exp κ ^ 2 * deriv psi (exp κ) - exp κ - share y₀ * beta (exp κ) + exp κ * share y₀ * phi (τ - κ - y₀) := by
        have p := share_phi y₀
        have p1 : phi (-y₀) = exp (-y₀) - 1 + y₀ := by unfold phi; ring
        have p2 : phi (τ - κ - y₀) = exp τ / exp κ * exp (-y₀) - 1 - τ + κ + y₀ := by
          have : exp (τ - κ - y₀) = exp τ / exp κ * exp (-y₀) := by rw [← exp_sub, ← exp_add]; congr 1
          unfold phi; rw [this]; ring
        have p3 : beta (exp κ) = exp κ * (κ - psi (exp κ)) := by unfold beta; rw [log_exp]
        rw [p1] at p
        rw [p2, p3]; unfold tiltE; rw [log_exp]
        field_simp
        linear_combination (-(exp κ)) * p
      have : 0 < exp κ ^ 2 * tiltE (exp κ) (G y₀ / exp κ) (share y₀ / exp κ) ((G y₀ ^ 2 - share y₀ * exp (-y₀)) / exp κ ^ 2) (exp τ) := by
        rw [e]
        have := mul_nonneg (mul_nonneg hk.le a0) (phi_nonneg (τ - κ - y₀))
        have : share y₀ * beta (exp κ) ≤ 1 / 2 * 1 := mul_le_mul a1 b.le (by linarith) (by norm_num)
        linarith
      exact pos_of_mul_pos_right this (by positivity)
    · obtain ⟨z, rfl⟩ : ∃ z, q = exp z := ⟨log q, (exp_log hq).symm⟩
      refine second κ h2 a0 a1 (fun y => ?_) z
      have e : left (share y₀) (G y₀ ^ 2 - share y₀ * exp (-y₀)) (G y₀) y = Ch y y₀ := by unfold left Ch; ring
      rw [e]; exact half_square y y₀

/-- Lemma 8's conditions hold at every shape, in every direction. -/
theorem tilted (k : ℝ) (hk : 0 < k) (s : ℝ) : Tilted k s := by
  rcases le_total k 2 with h | h
  · exact tilted_small hk h s
  · exact tilted_large h s

/-- **Theorem 19** of gamma_beta_gompertz.rst. A Gamma with exact failures, one at least, and units still running, with any weights: a point at which the log-likelihood has no slope is the best answer, and it is higher there than anywhere else. So there is no more than one such point. -/
theorem gamma_one_peak {rows : List Row} (h : ∀ row ∈ rows, row.Watched) (hf : ∃ row ∈ rows, IsFailure row) {κ θ : ℝ} (h1 : likOne rows 1 0 κ θ = 0) (h2 : likOne rows 0 1 κ θ = 0) :
    ∀ p, p ≠ (κ, θ) → scaledLik rows p < scaledLik rows (κ, θ) := gamma_one_peak_of_tilts h hf tilted h1 h2

end Surpyval.GammaRunningTilts

#print axioms Surpyval.GammaRunningTilts.tilted_large
#print axioms Surpyval.GammaRunningTilts.tilted
#print axioms Surpyval.GammaRunningTilts.gamma_one_peak
