import SurpyvalProofs.GammaRunningCurve
import SurpyvalProofs.GammaRunningSeries
import SurpyvalProofs.GammaRunningSmall

/-!
# Shapes from 2 on: the part without the direction

Part 2 of the proof of Theorem 19 of `docs/proofs/gamma_beta_gompertz.rst`. With `y = log(q / k)` and the curve `G` of `GammaRunningCurve`, the difference of the two sides of (ii), times the chance beyond `q` and `k²`, is a square, a part that `GammaRunningShare` bounds, and `Rz`, in which the direction `s` is only in the number
`a`. `Vv` is `k E[log(X / q)] - G E[X - q] - G₁`, times the chance: it is not below 0 and at most `G₂ / q` times that of `E[X - q]`. `R_slope`: the slope of `Rz`; its leading part has the sign of `-y`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaRunningRest

open GammaDirectDigamma GammaRunningCurve GammaRunningSmall GammaRunningSeries GammaDirectRunning

variable (κ : ℝ)

/-- A function that does not rise, and goes to 0, is not below 0. -/
lemma nonneg_of_falls {H H' : ℝ → ℝ} (d : ∀ x, HasDerivAt H (H' x) x) (n : ∀ x, H' x ≤ 0) (l : Tendsto H atTop (𝓝 0)) (x : ℝ) : 0 ≤ H x := by
  have anti : Antitone H := antitone_of_deriv_nonpos (fun y => (d y).differentiableAt) fun y => by rw [(d y).deriv]; exact n y
  exact le_of_tendsto l ((eventually_ge_atTop x).mono fun y hy => anti hy)

/-! ## The mean of `X - q` -/

/-- `E[X - q] ≤ k`, for `k ≥ 1`. -/
lemma M_le (hk : 1 ≤ exp κ) (z : ℝ) : Mz κ z ≤ exp κ * Fz κ z := by
  have h := nonneg_of_falls (H := fun z => Fz κ z - exp (-z) * dn κ z) (H' := fun x => -((exp κ - 1) * (exp (-x) * dn κ x))) (fun x => by
    have d := (F_slope κ x).sub (((hasDerivAt_neg x).exp).mul (dn_slope κ x))
    refine d.congr_deriv ?_
    have : exp (-x) * exp x = 1 := by rw [← exp_add]; simp
    linear_combination (dn κ x) * this) (fun x => neg_nonpos.2 (mul_nonneg (by linarith) (mul_pos (exp_pos _) (dn_pos κ x)).le)) (by
    have a : Tendsto (fun z => exp (-z) * dn κ z) atTop (𝓝 0) := by simpa using (tendsto_exp_neg_atTop_nhds_zero).mul (dn_top κ)
    simpa using (F_top κ).sub a) z
  have e : exp z * (exp (-z) * dn κ z) = dn κ z := by rw [← mul_assoc, ← exp_add]; simp
  have := mul_nonneg (exp_pos z).le h
  rw [mul_sub, e] at this
  unfold Mz; linarith

/-- `E[X - q] ≥ 1`, for `k ≥ 1`. -/
lemma F_le_M (hk : 1 ≤ exp κ) (z : ℝ) : Fz κ z ≤ Mz κ z := by
  have h := nonneg_of_falls (H := fun z => Mz κ z - Fz κ z) (H' := fun x => -(exp κ * Fz κ x - Mz κ x)) (fun x => ((M_slope κ x).sub (F_slope κ x)).congr_deriv (by unfold Mz; ring))
    (fun x => by linarith [M_le κ hk x]) (by simpa using (M_top κ).sub (F_top κ)) z
  linarith

/-! ## `Vv` -/

/-- `k E[log(X / q)] - G E[X - q] - G₁`, times the chance beyond `q = e^z`. -/
noncomputable def Vv (z : ℝ) : ℝ := exp κ * Qz κ z - G (z - κ) * Mz κ z - G1 (z - κ) * Fz κ z

lemma shift {f f' : ℝ → ℝ} (h : ∀ y, HasDerivAt f (f' y) y) (z : ℝ) : HasDerivAt (fun z => f (z - κ)) (f' (z - κ)) z := by
  have := (h (z - κ)).comp z ((hasDerivAt_id z).sub_const κ)
  exact this.congr_deriv (mul_one _)

lemma e_shift (z : ℝ) : exp z = exp κ * exp (z - κ) := by rw [← exp_add]; congr 1; ring

lemma V_slope (z : ℝ) : HasDerivAt (Vv κ) (-(G2 (z - κ) * Fz κ z)) z := by
  have d := (((Q_slope κ z).const_mul (exp κ)).sub ((shift κ G_slope z).mul (M_slope κ z))).sub ((shift κ G1_slope z).mul (F_slope κ z))
  refine d.congr_deriv ?_
  have o := one_G (z - κ)
  have e := e_shift κ z
  have m : dn κ z = Mz κ z - (exp κ - exp z) * Fz κ z := by unfold Mz; ring
  rw [m, e]
  linear_combination (-(exp κ * Fz κ z)) * o

lemma G_top_bound {z : ℝ} (hz : κ ≤ z) : |G (z - κ)| ≤ 1 ∧ |G1 (z - κ)| ≤ 1 := by
  have h : 0 ≤ z - κ := by linarith
  constructor
  · rw [abs_of_pos (G_pos _)]; exact G_right h
  · rw [abs_le]; constructor <;> linarith [G1_low (z - κ), G1_neg (z - κ)]

lemma bounded_mul {f g : ℝ → ℝ} {C : ℝ} (hg : Tendsto g atTop (𝓝 0)) (hf : ∀ᶠ z in atTop, |f z| ≤ C) : Tendsto (fun z => f z * g z) atTop (𝓝 0) := by
  have a : Tendsto (fun z => C * |g z|) atTop (𝓝 0) := by simpa using hg.abs.const_mul C
  refine squeeze_zero_norm' (hf.mono fun z hz => ?_) a
  rw [norm_mul]; exact mul_le_mul_of_nonneg_right hz (abs_nonneg _)

lemma V_top : Tendsto (Vv κ) atTop (𝓝 0) := by
  have ev := eventually_ge_atTop κ
  have a := (Q_top κ).const_mul (exp κ)
  have b := bounded_mul (M_top κ) (ev.mono fun z hz => (G_top_bound κ hz).1)
  have c := bounded_mul (F_top κ) (ev.mono fun z hz => (G_top_bound κ hz).2)
  have := (a.sub b).sub c
  rw [mul_zero, sub_zero, sub_zero] at this; exact this

lemma V_nonneg (z : ℝ) : 0 ≤ Vv κ z :=
  nonneg_of_falls (V_slope κ) (fun x => neg_nonpos.2 (mul_nonneg (G2_bounds _).1 (F_pos κ x).le)) (V_top κ) z

/-- `Vv ≤ G₂ / q` times `E[X - q]` and the chance. -/
lemma V_le (z : ℝ) : Vv κ z * exp z ≤ G2 (z - κ) * Mz κ z := by
  have h := nonneg_of_falls (H := fun z => G2 (z - κ) * exp (-z) * Mz κ z - Vv κ z) (H' := fun x => (G3 (x - κ) - G2 (x - κ)) * exp (-x) * Mz κ x) (fun x => by
    have d := (((shift κ G2_slope x).mul ((hasDerivAt_neg x).exp)).mul (M_slope κ x)).sub (V_slope κ x)
    refine d.congr_deriv ?_
    have : exp (-x) * exp x = 1 := by rw [← exp_add]; simp
    simp only [Pi.mul_apply]
    linear_combination (-(G2 (x - κ) * Fz κ x)) * this) (fun x => by
      have := (G2_bounds (x - κ)).2.2
      exact mul_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonpos_of_nonneg (by linarith) (exp_pos _).le) (M_pos κ x).le) (by
    have b := bounded_mul (f := fun z => G2 (z - κ) * exp (-z)) (C := 1) (M_top κ) ((eventually_ge_atTop 0).mono fun z hz => by
      obtain ⟨b1, b2, -⟩ := G2_bounds (z - κ)
      have : exp (-z) ≤ 1 := exp_le_one_iff.2 (by linarith)
      rw [abs_of_nonneg (mul_nonneg b1 (exp_pos _).le)]
      calc _ ≤ 1 / 6 * 1 := mul_le_mul b2 this (exp_pos _).le (by norm_num)
        _ ≤ 1 := by norm_num)
    simpa using b.sub (V_top κ)) z
  have e : exp (-z) * exp z = 1 := by rw [← exp_add]; simp
  have := mul_nonneg h (exp_pos z).le
  have e2 : (G2 (z - κ) * exp (-z) * Mz κ z - Vv κ z) * exp z = G2 (z - κ) * Mz κ z - Vv κ z * exp z := by linear_combination (G2 (z - κ) * Mz κ z) * e
  linarith

/-- `r = Vv / E[X - q]`, over the chance: `0 ≤ r ≤ G₂ / q ≤ 1 / (6 q)`. -/
noncomputable def rv (z : ℝ) : ℝ := Vv κ z / Mz κ z

lemma rv_bounds (z : ℝ) : 0 ≤ rv κ z ∧ rv κ z * exp z ≤ G2 (z - κ) := by
  have hM := M_pos κ z
  refine ⟨div_nonneg (V_nonneg κ z) hM.le, ?_⟩
  unfold rv; rw [div_mul_eq_mul_div, div_le_iff₀ hM]; exact V_le κ z

/-! ## The part without the direction, and its slope -/

variable (a : ℝ)

noncomputable def Rz (z : ℝ) : ℝ :=
  exp κ ^ 2 * (dpsi κ * Fz κ z - L2z κ z + Lz κ z ^ 2 / Fz κ z) - a * exp κ * (Lz κ z - psi (exp κ) * Fz κ z) -
    dn κ z * (G (z - κ) + G1 (z - κ) + G (z - κ) * G1 (z - κ) - a * G (z - κ) + (Mz κ z * G (z - κ) + Vv κ z) ^ 2 / (Fz κ z * Mz κ z))

/-- The slope of `Rz` over the density. -/
noncomputable def Jz (z : ℝ) : ℝ :=
  (G (z - κ) - 1) * G2 (z - κ) - (1 - a) * (1 / 2 + G1 (z - κ)) - (spread (exp κ) - 1 / 2) + a * (beta (exp κ) - 1 / 2) + 2 * G2 (z - κ) * rv κ z - exp z * rv κ z ^ 2

theorem R_slope (z : ℝ) : HasDerivAt (Rz κ a) (dn κ z * Jz κ a z) z := by
  have hF := (F_pos κ z).ne'
  have hM := (M_pos κ z).ne'
  have g0 := shift κ G_slope z
  have g1 := shift κ G1_slope z
  have d1 := (((F_slope κ z).const_mul (dpsi κ)).sub (L2_slope κ z)).add (((L_slope κ z).fun_pow 2).div (F_slope κ z) hF)
  have d2 := (L_slope κ z).sub ((F_slope κ z).const_mul (psi (exp κ)))
  have d3 := ((((M_slope κ z).mul g0).add (V_slope κ z)).fun_pow 2).div ((F_slope κ z).mul (M_slope κ z)) (mul_ne_zero hF hM)
  have d4 := (((g0.add g1).add (g0.mul g1)).sub (g0.const_mul a)).add d3
  have d := ((d1.const_mul (exp κ ^ 2)).sub (d2.const_mul (a * exp κ))).sub ((dn_slope κ z).mul d4)
  refine d.congr_deriv ?_
  have R1 : z = κ - (1 - exp (z - κ)) * G (z - κ) := by have := y_G (z - κ); linarith
  have R2 := one_G (z - κ)
  have e := e_shift κ z
  have m : dn κ z = Mz κ z - (exp κ - exp z) * Fz κ z := by unfold Mz; ring
  have eQ : Qz κ z = (Vv κ z + G (z - κ) * Mz κ z + G1 (z - κ) * Fz κ z) / exp κ := by have := (exp_pos κ).ne'; unfold Vv; field_simp; ring
  have eL : Lz κ z = Qz κ z + z * Fz κ z := by unfold Qz; ring
  have hs : spread (exp κ) = exp κ ^ 2 * dpsi κ - exp κ := rfl
  have hb : beta (exp κ) = exp κ * (κ - psi (exp κ)) := by unfold beta; rw [log_exp]
  have hk := (exp_pos κ).ne'
  simp only [Pi.add_apply, Pi.mul_apply, Pi.sub_apply, Pi.div_apply, Pi.pow_apply, Nat.cast_ofNat, Nat.add_one_sub_one, pow_one]
  unfold Jz rv
  rw [hs, hb, eL, eQ, m, e]
  generalize G2 (z - κ) = g2 at *
  generalize G1 (z - κ) = g1' at *
  generalize G (z - κ) = g at *
  generalize dpsi κ = D at *
  generalize psi (exp κ) = p at *
  generalize Vv κ z = V at *
  generalize Fz κ z = F at *
  generalize Mz κ z = M at *
  generalize exp (z - κ) = t at *
  generalize exp κ = k at *
  have key : z = κ + (z - κ) := by ring
  generalize hy : z - κ = y at *
  have R1' : y + (1 - t) * g = 0 := by linarith
  have R2' : (1 - t) * g1' + 1 - t * g = 0 := by linarith
  rw [key]
  clear key hy R1 R2 e m eQ eL hs hb d d1 d2 d3 d4 g0 g1
  have hk' : k ≠ 0 := hk
  linear_combination (norm := (field_simp; ring)) ((M - (k - k * t) * F) * a * k) * R1' - ((M - (k - k * t) * F) * (g + 1) * k) * R2'

end Surpyval.GammaRunningRest
