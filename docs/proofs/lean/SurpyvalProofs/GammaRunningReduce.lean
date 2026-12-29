import SurpyvalProofs.GammaRunningScaled

/-!
# Lemma 8's inequality from two conditions in the scale of the mode

For Theorem 19 of `docs/proofs/gamma_beta_gompertz.rst`, shapes from 2 on. `s = (1 + ε σ) / k`, `ω = P - ℓ + σ Q`, and the tilt is `E(z) = m + a P(z + ζ)` in place of `k² e`: its least value is `m > 0`, at `z = -ζ`. `tilted_scaled` asks for no integral:

- from the left that `∫ (ω² - E)` up to `z` is not below 0 for `z ≤ zc`; it is at least `B` times the density for a `B` with `B' - Q B ≤ ω² - E` (`scaled_start`, `scaled_step`);
- from the right, beyond `zc`, that `2 D (H D - ω') < E'` for all numbers `H` and `D` with `D² = E` that keep the bounds which the hazard and the mean of `ω` have.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaRunningReduce

open GammaDirectDigamma GammaDirectScale GammaDirectSlopes GammaDirectRunning GammaBetaGompertzTilts GammaRunningSmall GammaRunningLeftRight GammaRunningScaled

/-- `ω`. -/
noncomputable def om (ε l σ z : ℝ) : ℝ := PP ε z - l + σ * QQ ε z

/-- `E`. -/
noncomputable def EE (ε m a ζ z : ℝ) : ℝ := m + a * PP ε (z + ζ)

/-- `P(z + ζ)`, in terms of `P(z)` and `Q(z)`. -/
lemma PP_add {ε : ℝ} (hε : 0 < ε) (z ζ : ℝ) : PP ε (z + ζ) = PP ε z + QQ ε ζ * QQ ε z + PP ε ζ := by
  unfold PP QQ tt; rw [mul_add, exp_add]; field_simp; ring

lemma QQ_add {ε : ℝ} (hε : 0 < ε) (z ζ : ℝ) : QQ ε (z + ζ) = QQ ε z + QQ ε ζ * tt ε z := by
  unfold QQ tt; rw [mul_add, exp_add]; field_simp; ring

variable (κ σ m a ζ : ℝ)

/-- The direction. -/
noncomputable def ss : ℝ := (1 + eps κ * σ) / exp κ
noncomputable def al : ℝ := a / exp κ
noncomputable def la : ℝ := ss κ σ ^ 2 - (a + eps κ * (a * QQ (eps κ) ζ)) / exp κ ^ 2

lemma spread_def : spread (exp κ) = exp κ ^ 2 * dpsi κ - exp κ := rfl

/-- `k² e = E`. -/
lemma e_eq' (ha : a * (beta (exp κ) + PP (eps κ) ζ) = σ ^ 2 + spread (exp κ) - m) (z : ℝ) :
    eo κ (ss κ σ) (al κ a) (la κ σ a ζ) (at' κ z) = eps κ ^ 4 * EE (eps κ) m a ζ z := by
  have hε := eps_pos κ
  have k := k_eq κ
  have em : m = σ ^ 2 + spread (exp κ) - a * (beta (exp κ) + PP (eps κ) ζ) := by linarith
  unfold EE; rw [PP_add hε, em]
  unfold eo tiltE al la ss
  rw [log_exp, show deriv psi (exp κ) = dpsi κ from rfl, spread_def]
  unfold beta; rw [log_exp]
  have x : exp (at' κ z) = tt (eps κ) z / eps κ ^ 2 := age_eq κ z
  have t := tt_eq hε z
  have p : at' κ z = κ + (tt (eps κ) z - 1 - eps κ ^ 2 * PP (eps κ) z) := by unfold at' PP; field_simp; ring
  rw [x, p, t, k]
  generalize QQ (eps κ) z = Q
  generalize PP (eps κ) z = P
  generalize QQ (eps κ) ζ = Q0
  generalize PP (eps κ) ζ = P0
  generalize dpsi κ = d
  generalize psi (1 / eps κ ^ 2) = c
  generalize eps κ = ε at *
  field_simp; ring

/-- `W = -ω / k`. -/
lemma W_eq (z : ℝ) : Wo κ (ss κ σ) (at' κ z) = -(eps κ ^ 2 * om (eps κ) (beta (exp κ)) σ z) := by
  have hε := eps_pos κ
  have k := k_eq κ
  unfold Wo om ss beta; rw [log_exp]
  have x : exp (at' κ z) = tt (eps κ) z / eps κ ^ 2 := age_eq κ z
  have t := tt_eq hε z
  have p : at' κ z = κ + (tt (eps κ) z - 1 - eps κ ^ 2 * PP (eps κ) z) := by unfold at' PP; field_simp; ring
  rw [x, p, t, k]
  field_simp; ring

/-- The mean of `ω` above, less `ω`. -/
noncomputable def DD (z : ℝ) : ℝ := D0 κ z + σ * (Hz κ z - QQ (eps κ) z)

lemma Del_eq (z : ℝ) : Del κ (ss κ σ) (at' κ z) = -(eps κ ^ 2 * DD κ σ z) := by
  have hε := eps_pos κ
  have hF := F_pos κ (at' κ z)
  have k := k_eq κ
  have v : V1 κ (ss κ σ) (at' κ z) = Lz κ (at' κ z) - ss κ σ * (exp κ * Fz κ (at' κ z) + dn κ (at' κ z)) - (psi (exp κ) - ss κ σ * exp κ) * Fz κ (at' κ z) := by
    unfold V1
    have e : Wo κ (ss κ σ) = fun τ => 1 * (1 * τ + -(ss κ σ) * exp τ) + -(psi (exp κ) - ss κ σ * exp κ) * 1 := by funext τ; unfold Wo; ring
    rw [e, tail_lin (lin_int (small_time κ).int (small_age κ).int 1 _) (small_one κ).int, tail_lin (small_time κ).int (small_age κ).int, tail_age]
    unfold Lz Fz; ring
  have m1 : Hz κ z - QQ (eps κ) z = mz κ z / fz κ z := by
    rw [mz_eq]; have := (fz_pos κ z).ne'; unfold Hz; field_simp
  unfold DD D0; rw [m1]
  unfold Del Yz mz qz Mz Qz fz Wo; rw [v]
  unfold ss; rw [k]
  field_simp; ring

lemma haz_eq (z : ℝ) : haz κ (at' κ z) = Hz κ z / eps κ := by
  have := (eps_pos κ).ne'; have := (F_pos κ (at' κ z)).ne'
  unfold haz Hz dz fz; field_simp

/-- `∫ (ω² - E)` up to `z`, but for a factor. -/
noncomputable def Az (z : ℝ) : ℝ := Al κ (ss κ σ) (al κ a) (la κ σ a ζ) (at' κ z)

lemma back (τ : ℝ) : at' κ ((τ - κ) / eps κ) = τ := by have := (eps_pos κ).ne'; unfold at'; field_simp; ring

lemma low_iff (τ z : ℝ) : (τ - κ) / eps κ ≤ z ↔ τ ≤ at' κ z := by rw [div_le_iff₀ (eps_pos κ)]; unfold at'; constructor <;> intro h <;> linarith

lemma ge_iff (τ z : ℝ) : z ≤ (τ - κ) / eps κ ↔ at' κ z ≤ τ := by rw [le_div_iff₀ (eps_pos κ)]; unfold at'; constructor <;> intro h <;> linarith

lemma slope_back {B B' : ℝ → ℝ} {τ : ℝ} (h : HasDerivAt B (B' ((τ - κ) / eps κ)) ((τ - κ) / eps κ)) :
    HasDerivAt (fun τ => eps κ ^ 5 * B ((τ - κ) / eps κ)) (eps κ ^ 4 * B' ((τ - κ) / eps κ)) τ := by
  have hε := eps_pos κ
  have i : HasDerivAt (fun τ => (τ - κ) / eps κ) (1 / eps κ) τ := ((hasDerivAt_id τ).sub_const κ).div_const _
  exact ((h.comp τ i).const_mul (eps κ ^ 5)).congr_deriv (by field_simp)

lemma cond_back (ha : a * (beta (exp κ) + PP (eps κ) ζ) = σ ^ 2 + spread (exp κ) - m) {B B' : ℝ → ℝ} {τ : ℝ}
    (l : B' ((τ - κ) / eps κ) - QQ (eps κ) ((τ - κ) / eps κ) * B ((τ - κ) / eps κ) ≤ om (eps κ) (beta (exp κ)) σ ((τ - κ) / eps κ) ^ 2 - EE (eps κ) m a ζ ((τ - κ) / eps κ)) :
    eps κ ^ 4 * B' ((τ - κ) / eps κ) + (exp κ - exp τ) * (eps κ ^ 5 * B ((τ - κ) / eps κ)) ≤ Wo κ (ss κ σ) τ ^ 2 - eo κ (ss κ σ) (al κ a) (la κ σ a ζ) τ := by
  have hε := eps_pos κ
  set z := (τ - κ) / eps κ with hz
  have ez : at' κ z = τ := back κ τ
  rw [← ez, W_eq, e_eq' κ σ m a ζ ha]
  have g := age_sub κ z
  have g2 : exp κ - exp (at' κ z) = -(QQ (eps κ) z / eps κ) := by unfold at'; linarith
  rw [g2]
  have e4 : 0 ≤ eps κ ^ 4 := by positivity
  have := mul_le_mul_of_nonneg_left l e4
  calc _ = eps κ ^ 4 * (B' z - QQ (eps κ) z * B z) := by field_simp; ring
    _ ≤ _ := this
    _ = _ := by ring

/-- **From the left**, from `-∞` on. -/
theorem scaled_start (ha : a * (beta (exp κ) + PP (eps κ) ζ) = σ ^ 2 + spread (exp κ) - m) {zc : ℝ} {B B' : ℝ → ℝ} (d : ∀ z ≤ zc, HasDerivAt B (B' z) z)
    (hB : ∀ z ≤ zc, 0 ≤ B z) (hC : ∃ C, ∀ z ≤ zc, B z ≤ C * (1 + PP (eps κ) z) ^ 2)
    (left : ∀ z ≤ zc, B' z - QQ (eps κ) z * B z ≤ om (eps κ) (beta (exp κ)) σ z ^ 2 - EE (eps κ) m a ζ z) {z : ℝ} (hz : z ≤ zc) :
    eps κ ^ 5 * B z * dz κ z ≤ Az κ σ a ζ z := by
  have hε := eps_pos κ
  have k := k_eq κ
  have main := left_start κ (ss κ σ) (al κ a) (la κ σ a ζ) (τc := at' κ zc) (B := fun τ => eps κ ^ 5 * B ((τ - κ) / eps κ)) (B' := fun τ => eps κ ^ 4 * B' ((τ - κ) / eps κ))
      (fun τ h => slope_back κ (d _ ((low_iff κ τ zc).mpr h))) (fun τ h => cond_back κ σ m a ζ ha (left _ ((low_iff κ τ zc).mpr h))) ?_ (τ := at' κ z) ?_
  · have e : (at' κ z - κ) / eps κ = z := by unfold at'; field_simp; ring
    simp only [e] at main; exact main
  · obtain ⟨C, hC⟩ := hC
    -- `P` in the scale is the page's
    have pe : ∀ τ, PP (eps κ) ((τ - κ) / eps κ) = pOf κ κ τ := fun τ => by
      unfold PP tt pOf phi; rw [k]; rw [mul_div_cancel₀ _ hε.ne']; field_simp
    have sm : Small κ fun τ => 1 + pOf κ κ τ := ⟨continuous_const.add (continuous_pOf κ κ), 1, zero_le_one, fun τ => by
      have := pOf_nonneg κ κ τ; rw [abs_of_nonneg (by linarith), one_mul]⟩
    have v : Tendsto (fun τ => (1 + pOf κ κ τ) * (1 + pOf κ κ τ) * dn κ τ) atBot (𝓝 0) := sm.vanish sm (p_grows κ).2
    have v2 := v.const_mul (eps κ ^ 5 * C)
    rw [mul_zero] at v2
    refine squeeze_zero' ?_ ?_ v2
    · filter_upwards [eventually_le_atBot (at' κ zc)] with τ h using mul_nonneg (mul_nonneg (by positivity) (hB _ ((low_iff κ τ zc).mpr h))) (dn_pos κ τ).le
    · filter_upwards [eventually_le_atBot (at' κ zc)] with τ h
      have := hC _ ((low_iff κ τ zc).mpr h)
      rw [pe] at this
      have h5 : 0 ≤ eps κ ^ 5 := by positivity
      calc _ ≤ eps κ ^ 5 * (C * (1 + pOf κ κ τ) ^ 2) * dn κ τ := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left this h5) (dn_pos κ τ).le
        _ = _ := by ring
  · unfold at'; nlinarith

/-- From one `z` to the next. -/
theorem scaled_step (ha : a * (beta (exp κ) + PP (eps κ) ζ) = σ ^ 2 + spread (exp κ) - m) {z0 zc : ℝ} {B B' : ℝ → ℝ} (d : ∀ z, z0 ≤ z → z ≤ zc → HasDerivAt B (B' z) z)
    (left : ∀ z, z0 ≤ z → z ≤ zc → B' z - QQ (eps κ) z * B z ≤ om (eps κ) (beta (exp κ)) σ z ^ 2 - EE (eps κ) m a ζ z) (h0 : eps κ ^ 5 * B z0 * dz κ z0 ≤ Az κ σ a ζ z0)
    {z : ℝ} (h1 : z0 ≤ z) (hz : z ≤ zc) : eps κ ^ 5 * B z * dz κ z ≤ Az κ σ a ζ z := by
  have hε := eps_pos κ
  have e : ∀ z, (at' κ z - κ) / eps κ = z := fun z => by unfold at'; field_simp; ring
  have main := left_step κ (ss κ σ) (al κ a) (la κ σ a ζ) (τ0 := at' κ z0) (τc := at' κ zc) (B := fun τ => eps κ ^ 5 * B ((τ - κ) / eps κ)) (B' := fun τ => eps κ ^ 4 * B' ((τ - κ) / eps κ))
      (fun τ h h' => slope_back κ (d _ ((ge_iff κ τ z0).mpr h) ((low_iff κ τ zc).mpr h'))) (fun τ h h' => cond_back κ σ m a ζ ha (left _ ((ge_iff κ τ z0).mpr h) ((low_iff κ τ zc).mpr h')))
      (by simp only [e]; exact h0) (τ := at' κ z) (by unfold at'; nlinarith) (by unfold at'; nlinarith)
  simp only [e] at main; exact main

/-- **The two sides are enough.** -/
theorem tilted_scaled (hm : 0 < m) (ha0 : 0 ≤ a) (ha : a * (beta (exp κ) + PP (eps κ) ζ) = σ ^ 2 + spread (exp κ) - m) (zc : ℝ) (left : ∀ z ≤ zc, 0 ≤ Az κ σ a ζ z)
    (right : ∀ z, zc < z → DD κ σ z ^ 2 = EE (eps κ) m a ζ z →
      2 * DD κ σ z * (Hz κ z * DD κ σ z - (QQ (eps κ) z + σ * tt (eps κ) z)) < a * QQ (eps κ) (z + ζ)) : Tilted (exp κ) (ss κ σ) := by
  have hε := eps_pos κ
  have k := k_eq κ
  have pos : ∀ τ, 0 < eo κ (ss κ σ) (al κ a) (la κ σ a ζ) τ := fun τ => by
    rw [← back κ τ, e_eq' κ σ m a ζ ha]
    have := PP_nonneg hε ((τ - κ) / eps κ + ζ)
    unfold EE; positivity
  have L : ∀ τ ≤ at' κ zc, 0 ≤ Uz κ (ss κ σ) (al κ a) (la κ σ a ζ) τ := by
    intro τ hτ
    have := left _ ((low_iff κ τ zc).mpr hτ)
    unfold Az at this; rw [back] at this
    exact left_nonneg _ _ _ _ this
  refine tilted_of_U κ (ss κ σ) (al κ a) (la κ σ a ζ) pos fun τ => ?_
  rcases le_total τ (at' κ zc) with h | h
  · exact L τ h
  refine right_nonneg κ (ss κ σ) (al κ a) (la κ σ a ζ) (L _ le_rfl) (fun τ hτ hD => ?_) h
  have hz : zc < (τ - κ) / eps κ := by rw [lt_div_iff₀ hε]; unfold at' at hτ; linarith
  set z := (τ - κ) / eps κ with hz'
  have ez : at' κ z = τ := back κ τ
  rw [← ez, Del_eq, e_eq' κ σ m a ζ ha] at hD
  have hD2 : DD κ σ z ^ 2 = EE (eps κ) m a ζ z := by
    have e4 : eps κ ^ 4 ≠ 0 := by positivity
    refine mul_left_cancel₀ e4 ?_
    linear_combination hD
  have r := right z hz hD2
  rw [← ez, Del_eq, haz_eq]
  have x : exp (at' κ z) = tt (eps κ) z / eps κ ^ 2 := age_eq κ z
  have e3 : 0 < eps κ ^ 3 := by positivity
  have := mul_lt_mul_of_pos_left r e3
  have t := tt_eq hε z
  rw [QQ_add hε] at this
  have left' : 2 * -(eps κ ^ 2 * DD κ σ z) * (Hz κ z / eps κ * -(eps κ ^ 2 * DD κ σ z) - (1 - ss κ σ * exp (at' κ z))) = eps κ ^ 3 * (2 * DD κ σ z * (Hz κ z * DD κ σ z - (QQ (eps κ) z + σ * tt (eps κ) z))) := by
    rw [x]; unfold ss; rw [k, t]; field_simp; ring
  have right' : (ss κ σ ^ 2 - la κ σ a ζ) * exp (at' κ z) - al κ a = eps κ ^ 3 * (a * (QQ (eps κ) z + QQ (eps κ) ζ * tt (eps κ) z)) := by
    rw [x]; unfold la al; rw [k, t]; field_simp; ring
  rw [left', right']; exact this

end Surpyval.GammaRunningReduce

#print axioms Surpyval.GammaRunningReduce.tilted_scaled
