import SurpyvalProofs.GammaRunningLeftRight

/-!
# The scale of the mode, and what is known of the hazard and of the mean above

For Theorem 19 of `docs/proofs/gamma_beta_gompertz.rst`, shapes from 2 on. `ε = 1 / √k`, `z = √k log(x / k)`, `t = e^(ε z)`, `Q = (t - 1) / ε`, `P = (t - 1 - ε z) / ε²`. In that scale `Hz` is the hazard, `Hz - Q` the mean of `Q` above `z` less `Q(z)`, and `D0` the
mean of `P` above `z` less `P(z)`.
-/

open Real Set Filter Topology MeasureTheory

set_option linter.unusedSectionVars false

namespace Surpyval.GammaRunningScaled

open GammaDirectDigamma GammaDirectScale GammaDirectSlopes GammaDirectRunning GammaBetaGompertzTilts GammaRunningSmall GammaRunningLeftRight

noncomputable def tt (ε z : ℝ) : ℝ := exp (ε * z)
noncomputable def QQ (ε z : ℝ) : ℝ := (tt ε z - 1) / ε
noncomputable def PP (ε z : ℝ) : ℝ := (tt ε z - 1 - ε * z) / ε ^ 2

section Elementary

variable {ε : ℝ} (hε : 0 < ε) (z : ℝ)
include hε

lemma tt_eq : tt ε z = 1 + ε * QQ ε z := by unfold QQ; field_simp; ring

lemma tt_slope : HasDerivAt (tt ε) (ε * tt ε z) z := by
  have := ((hasDerivAt_id z).const_mul ε).exp
  exact this.congr_deriv (by unfold tt; simp only [id]; ring)

lemma QQ_slope : HasDerivAt (QQ ε) (tt ε z) z := (((tt_slope hε z).sub_const 1).div_const ε).congr_deriv (by field_simp)

lemma PP_slope : HasDerivAt (PP ε) (QQ ε z) z :=
  ((((tt_slope hε z).sub_const 1).sub ((hasDerivAt_id z).const_mul ε)).div_const (ε ^ 2)).congr_deriv (by unfold QQ; field_simp)

lemma PP_nonneg : 0 ≤ PP ε z := by
  have := add_one_le_exp (ε * z)
  unfold PP tt; exact div_nonneg (by linarith) (by positivity)

lemma QQ_pos {z : ℝ} (hz : 0 < z) : 0 < QQ ε z := by
  have : 1 < exp (ε * z) := one_lt_exp_iff.mpr (by positivity)
  unfold QQ tt; exact div_pos (by linarith) hε

lemma QQ_neg {z : ℝ} (hz : z < 0) : QQ ε z < 0 := by
  have : exp (ε * z) < 1 := exp_lt_one_iff.mpr (mul_neg_of_pos_of_neg hε hz)
  unfold QQ tt; exact div_neg_of_neg_of_pos (by linarith) hε

end Elementary

/-! ## The scale -/

/-- `1 / √k`. -/
noncomputable def eps (κ : ℝ) : ℝ := exp (-(κ / 2))

variable (κ : ℝ)

lemma eps_pos : 0 < eps κ := exp_pos _

lemma eps_sq : eps κ ^ 2 * exp κ = 1 := by unfold eps; rw [← exp_natCast_mul, ← exp_add]; push_cast; ring_nf; simp

lemma k_eq : exp κ = 1 / eps κ ^ 2 := by have := eps_sq κ; have := (eps_pos κ).ne'; field_simp; linarith

lemma age_eq (z : ℝ) : exp (κ + eps κ * z) = tt (eps κ) z / eps κ ^ 2 := by rw [exp_add, k_eq]; unfold tt; ring

/-- `x - k` is `Q / ε`. -/
lemma age_sub (z : ℝ) : exp (κ + eps κ * z) - exp κ = QQ (eps κ) z / eps κ := by
  rw [age_eq, k_eq]; unfold QQ; have := (eps_pos κ).ne'; field_simp

/-- The place on the scale of the mode. -/
noncomputable def at' (z : ℝ) : ℝ := κ + eps κ * z

noncomputable def dz (z : ℝ) : ℝ := dn κ (at' κ z)
noncomputable def fz (z : ℝ) : ℝ := Fz κ (at' κ z) / eps κ
noncomputable def mz (z : ℝ) : ℝ := Mz κ (at' κ z)
noncomputable def qz (z : ℝ) : ℝ := Qz κ (at' κ z)

noncomputable def Hz (z : ℝ) : ℝ := dz κ z / fz κ z

/-- The mean of `P` above `z` less `P(z)`, times the chance. -/
noncomputable def Yz (z : ℝ) : ℝ := (mz κ z - exp κ * qz κ z) / eps κ

noncomputable def D0 (z : ℝ) : ℝ := Yz κ z / fz κ z

lemma at_slope (z : ℝ) : HasDerivAt (at' κ) (eps κ) z := (((hasDerivAt_id z).const_mul (eps κ)).const_add κ).congr_deriv (by ring)

lemma at_top : Tendsto (at' κ) atTop atTop := tendsto_atTop_add_const_left _ _ (tendsto_id.const_mul_atTop (eps_pos κ))

lemma dz_pos (z : ℝ) : 0 < dz κ z := dn_pos _ _
lemma fz_pos (z : ℝ) : 0 < fz κ z := div_pos (F_pos _ _) (eps_pos κ)
lemma Hz_pos (z : ℝ) : 0 < Hz κ z := div_pos (dz_pos κ z) (fz_pos κ z)

lemma dz_slope (z : ℝ) : HasDerivAt (dz κ) (-(QQ (eps κ) z * dz κ z)) z := by
  have h := (dn_slope κ (at' κ z)).comp z (at_slope κ z)
  refine h.congr_deriv ?_
  have e := age_sub κ z
  have := (eps_pos κ).ne'
  unfold at' dz at'
  have e2 : exp κ - exp (κ + eps κ * z) = -(QQ (eps κ) z / eps κ) := by linarith
  rw [e2]; field_simp

lemma fz_slope (z : ℝ) : HasDerivAt (fz κ) (-dz κ z) z := by
  have h := ((F_slope κ (at' κ z)).comp z (at_slope κ z)).div_const (eps κ)
  refine h.congr_deriv ?_
  have := (eps_pos κ).ne'
  unfold dz; field_simp

/-- `M = ε⁻¹ (d - Q f) ε`, in the scale. -/
lemma mz_eq (z : ℝ) : mz κ z = dz κ z - QQ (eps κ) z * fz κ z := by
  have e := age_sub κ z
  have := (eps_pos κ).ne'
  unfold mz Mz dz fz
  have e2 : exp κ - exp (at' κ z) = -(QQ (eps κ) z / eps κ) := by unfold at'; linarith
  rw [e2]; field_simp; ring

lemma Yz_slope (z : ℝ) : HasDerivAt (Yz κ) (-(QQ (eps κ) z * fz κ z)) z := by
  have h := (((M_slope κ (at' κ z)).comp z (at_slope κ z)).sub (((Q_slope κ (at' κ z)).comp z (at_slope κ z)).const_mul (exp κ))).div_const (eps κ)
  refine h.congr_deriv ?_
  have e := age_sub κ z
  have := (eps_pos κ).ne'
  unfold fz at' at *
  field_simp
  field_simp at e
  linear_combination -(Fz κ (κ + eps κ * z)) * e

/-! ## Limits far up -/

lemma dz_top : Tendsto (dz κ) atTop (𝓝 0) := (dn_top κ).comp (at_top κ)
lemma fz_top : Tendsto (fz κ) atTop (𝓝 0) := by
  have := ((F_top κ).comp (at_top κ)).div_const (eps κ)
  rw [zero_div] at this; exact this
lemma mz_top : Tendsto (mz κ) atTop (𝓝 0) := (M_top κ).comp (at_top κ)
lemma Yz_top : Tendsto (Yz κ) atTop (𝓝 0) := by
  have := (((M_top κ).comp (at_top κ)).sub (((Q_top κ).comp (at_top κ)).const_mul (exp κ))).div_const (eps κ)
  simp only [mul_zero, sub_zero, zero_div] at this; exact this
lemma Qf_top : Tendsto (fun z => QQ (eps κ) z * fz κ z) atTop (𝓝 0) := by
  have := (dz_top κ).sub (mz_top κ)
  rw [sub_zero] at this
  exact this.congr fun z => by rw [mz_eq]; ring

/-- What does not rise and tends to 0 is not below 0. -/
lemma nonneg_of_falls {H H' : ℝ → ℝ} {a : ℝ} (d : ∀ x, a ≤ x → HasDerivAt H (H' x) x) (n : ∀ x, a < x → H' x ≤ 0) (l : Tendsto H atTop (𝓝 0)) : 0 ≤ H a := by
  have anti : AntitoneOn H (Ici a) := antitoneOn_of_deriv_nonpos (convex_Ici a) (fun y hy => (d y hy).continuousAt.continuousWithinAt)
    (fun y hy => by rw [interior_Ici] at hy; exact (d y (le_of_lt hy)).differentiableAt.differentiableWithinAt) fun y hy => by
      rw [interior_Ici] at hy; rw [(d y (le_of_lt hy)).deriv]; exact n y hy
  refine le_of_tendsto l ?_
  filter_upwards [eventually_ge_atTop a] with y hy using anti self_mem_Ici hy hy

/-! ## The hazard -/

/-- `Q < H`. -/
lemma Q_lt_H (z : ℝ) : QQ (eps κ) z < Hz κ z := by
  have h1 : 0 < mz κ z := M_pos _ _
  rw [mz_eq] at h1
  unfold Hz; rw [lt_div_iff₀ (fz_pos κ z)]; linarith

/-- A bound `u` of the hazard beyond `z`, from `u' ≤ u (u - Q)`. -/
lemma H_le_of {u u' : ℝ → ℝ} {z : ℝ} (du : ∀ x, z ≤ x → HasDerivAt u (u' x) x) (hu : ∀ x, z ≤ x → 1 / 2 ≤ u x) (h : ∀ x, z ≤ x → u' x ≤ u x * (u x - QQ (eps κ) x)) : Hz κ z ≤ u z := by
  have key : 0 ≤ fz κ z - dz κ z / u z := by
    refine nonneg_of_falls (H := fun x => fz κ x - dz κ x / u x) (H' := fun x => -(dz κ x * (u x * (u x - QQ (eps κ) x) - u' x) / u x ^ 2)) (fun x hx => ?_) (fun x hx => ?_) ?_
    · have h0 : u x ≠ 0 := by have := hu x hx; positivity
      refine ((fz_slope κ x).sub ((dz_slope κ x).div (du x hx) h0)).congr_deriv ?_
      field_simp; ring
    · have h0 : 0 < u x := by have := hu x hx.le; linarith
      have := dz_pos κ x; have := h x hx.le
      exact neg_nonpos.mpr (div_nonneg (mul_nonneg (dz_pos κ x).le (by linarith)) (by positivity))
    · have q : Tendsto (fun x => dz κ x / u x) atTop (𝓝 0) := by
        have b : Tendsto (fun x => 2 * dz κ x) atTop (𝓝 0) := by simpa using (dz_top κ).const_mul 2
        refine squeeze_zero' ?_ ?_ b
        · filter_upwards [eventually_ge_atTop z] with x hx
          have := hu x hx; have := dz_pos κ x; positivity
        · filter_upwards [eventually_ge_atTop z] with x hx
          have h1 := hu x hx; have h2 := dz_pos κ x
          rw [div_le_iff₀ (by linarith)]; nlinarith
      simpa using (fz_top κ).sub q
  have h0 : 0 < u z := by have := hu z le_rfl; linarith
  have hf := fz_pos κ z
  unfold Hz; rw [div_le_iff₀ hf]
  rw [sub_nonneg, div_le_iff₀ h0] at key; linarith

/-- Below the mode, from the hazard at the mode. -/
lemma H_le_left {u0 : ℝ} (h0 : Hz κ 0 ≤ u0) {z : ℝ} (hz : z ≤ 0) : Hz κ z * (exp (PP (eps κ) z) / u0 - z) ≤ 1 := by
  have hu : 0 < u0 := (Hz_pos κ 0).trans_le h0
  -- `d(z) e^P` is a constant
  have const : ∀ x, dz κ x * exp (PP (eps κ) x) = dz κ 0 := by
    intro x
    have d : ∀ x, HasDerivAt (fun x => dz κ x * exp (PP (eps κ) x)) 0 x := fun x =>
      ((dz_slope κ x).mul (PP_slope (eps_pos κ) x).exp).congr_deriv (by ring)
    have := is_const_of_deriv_eq_zero (fun x => (d x).differentiableAt) (fun x => (d x).deriv) x 0
    rw [this]; unfold PP tt; simp
  have mono : fz κ 0 ≤ fz κ z + z * dz κ z := by
    have anti : AntitoneOn (fun x => fz κ x + x * dz κ x) (Iic 0) := by
      have d : ∀ x, HasDerivAt (fun x => fz κ x + x * dz κ x) (-(x * (QQ (eps κ) x * dz κ x))) x := fun x =>
        ((fz_slope κ x).add ((hasDerivAt_id x).mul (dz_slope κ x))).congr_deriv (by simp only [id]; ring)
      refine antitoneOn_of_deriv_nonpos (convex_Iic 0) (fun y _ => (d y).continuousAt.continuousWithinAt) (fun y _ => (d y).differentiableAt.differentiableWithinAt) fun y hy => ?_
      rw [interior_Iic] at hy; rw [(d y).deriv]
      have h1 := QQ_neg (eps_pos κ) (z := y) hy; have h2 := dz_pos κ y
      have : 0 ≤ y * (QQ (eps κ) y * dz κ y) := mul_nonneg_of_nonpos_of_nonpos (le_of_lt hy) (mul_nonpos_of_nonpos_of_nonneg h1.le h2.le)
      linarith
    simpa using anti hz (show (0 : ℝ) ∈ Iic 0 from le_refl (0 : ℝ)) hz
  have hf := fz_pos κ z; have hf0 := fz_pos κ 0
  have h1 : dz κ 0 / u0 ≤ fz κ 0 := by
    rw [div_le_iff₀ hu]
    have := (div_le_iff₀ hf0).mp h0; linarith
  have e : Hz κ z * (exp (PP (eps κ) z) / u0 - z) = (dz κ 0 / u0 - z * dz κ z) / fz κ z := by
    rw [← const z]; unfold Hz; field_simp
  rw [e, div_le_one hf]; linarith

/-! ## The mean of `P` above -/

lemma D0_lt_one (z : ℝ) : D0 κ z < 1 := by
  have := pos_of_falls (H := fun x => fz κ x - Yz κ x) (H' := fun x => -mz κ x) (a := z - 1) (fun x _ => ((fz_slope κ x).sub (Yz_slope κ x)).congr_deriv (by rw [mz_eq]; ring))
    (fun x _ => neg_lt_zero.mpr (M_pos _ _)) (by simpa using (fz_top κ).sub (Yz_top κ)) (show z - 1 < z by linarith)
  unfold D0; rw [div_lt_one (fz_pos κ z)]; linarith

lemma Y_nonneg {z : ℝ} (hz : 0 ≤ z) : 0 ≤ Yz κ z :=
  nonneg_of_falls (fun x _ => Yz_slope κ x) (fun x hx => neg_nonpos.mpr (mul_nonneg (QQ_pos (eps_pos κ) (hz.trans_lt hx)).le (fz_pos κ x).le)) (Yz_top κ)

lemma D0_nonneg {z : ℝ} (hz : 0 ≤ z) : 0 ≤ D0 κ z := div_nonneg (Y_nonneg κ hz) (fz_pos κ z).le

/-- Below the mode the mean of `P` above is at least 0. -/
lemma D0_ge {z : ℝ} (hz : z ≤ 0) : -PP (eps κ) z ≤ D0 κ z := by
  have anti : AntitoneOn (fun x => Yz κ x + PP (eps κ) x * fz κ x) (Iic 0) := by
    have d : ∀ x, HasDerivAt (fun x => Yz κ x + PP (eps κ) x * fz κ x) (-(PP (eps κ) x * dz κ x)) x := fun x =>
      ((Yz_slope κ x).add ((PP_slope (eps_pos κ) x).mul (fz_slope κ x))).congr_deriv (by ring)
    refine antitoneOn_of_deriv_nonpos (convex_Iic 0) (fun y _ => (d y).continuousAt.continuousWithinAt) (fun y _ => (d y).differentiableAt.differentiableWithinAt) fun y _ => ?_
    rw [(d y).deriv]
    exact neg_nonpos.mpr (mul_nonneg (PP_nonneg (eps_pos κ) y) (dz_pos κ y).le)
  have h := anti hz (show (0 : ℝ) ∈ Iic 0 from le_refl (0 : ℝ)) hz
  have p0 : PP (eps κ) 0 = 0 := by unfold PP tt; simp
  simp only [p0, zero_mul, add_zero] at h
  have := Y_nonneg κ le_rfl
  unfold D0; rw [le_div_iff₀ (fz_pos κ z)]; linarith

/-- A bound at the mode holds below it. -/
lemma D0_le_left {c : ℝ} (hc : 0 ≤ c) (h0 : D0 κ 0 ≤ c) {z : ℝ} (hz : z ≤ 0) : D0 κ z ≤ c := by
  have anti : AntitoneOn (fun x => c * fz κ x - Yz κ x) (Iic 0) := by
    have d : ∀ x, HasDerivAt (fun x => c * fz κ x - Yz κ x) (-(c * dz κ x) + QQ (eps κ) x * fz κ x) x := fun x =>
      (((fz_slope κ x).const_mul c).sub (Yz_slope κ x)).congr_deriv (by ring)
    refine antitoneOn_of_deriv_nonpos (convex_Iic 0) (fun y _ => (d y).continuousAt.continuousWithinAt) (fun y _ => (d y).differentiableAt.differentiableWithinAt) fun y hy => ?_
    rw [interior_Iic] at hy; rw [(d y).deriv]
    have h1 := mul_nonneg hc (dz_pos κ y).le
    have h2 := mul_nonpos_of_nonpos_of_nonneg (QQ_neg (eps_pos κ) (z := y) hy).le (fz_pos κ y).le
    linarith
  have h := anti hz (show (0 : ℝ) ∈ Iic 0 from le_refl (0 : ℝ)) hz
  have h1 := (div_le_iff₀ (fz_pos κ 0)).mp h0
  simp only at h
  unfold D0; rw [div_le_iff₀ (fz_pos κ z)]; linarith

/-- Above the mode: `D0 ≤ (1 + Q (H - Q)) / 2 - ε (0.3 Q - 0.02)`. -/
lemma D0_le {z : ℝ} (hz : 0 ≤ z) (h : ∀ x, z < x → 0.8 * QQ (eps κ) x * Hz κ x ≤ QQ (eps κ) x ^ 2 + 0.3 * tt (eps κ) x + 0.02 * Hz κ x) :
    D0 κ z ≤ (1 + QQ (eps κ) z * (Hz κ z - QQ (eps κ) z)) / 2 - eps κ * (0.3 * QQ (eps κ) z - 0.02) := by
  have hε := eps_pos κ
  have d : ∀ x, HasDerivAt (fun x => (fz κ x + QQ (eps κ) x * mz κ x) / 2 - eps κ * (0.3 * QQ (eps κ) x - 0.02) * fz κ x - Yz κ x)
      (eps κ * (0.8 * QQ (eps κ) x * dz κ x - QQ (eps κ) x ^ 2 * fz κ x - 0.3 * tt (eps κ) x * fz κ x - 0.02 * dz κ x)) x := by
    intro x
    have hm : HasDerivAt (mz κ) (-(tt (eps κ) x * fz κ x)) x := by
      have h : mz κ = fun x => dz κ x - QQ (eps κ) x * fz κ x := funext (mz_eq κ)
      rw [h]
      exact ((dz_slope κ x).sub ((QQ_slope hε x).mul (fz_slope κ x))).congr_deriv (by ring)
    refine (((((fz_slope κ x).add ((QQ_slope hε x).mul hm)).div_const 2).sub ((((((QQ_slope hε x).const_mul 0.3).sub_const 0.02)).const_mul (eps κ)).mul (fz_slope κ x))).sub (Yz_slope κ x)).congr_deriv ?_
    rw [mz_eq, tt_eq hε]; ring
  have l : Tendsto (fun x => (fz κ x + QQ (eps κ) x * mz κ x) / 2 - eps κ * (0.3 * QQ (eps κ) x - 0.02) * fz κ x - Yz κ x) atTop (𝓝 0) := by
    have x1 : Tendsto (fun x => exp (at' κ x) * dz κ x) atTop (𝓝 0) := by
      have h : Tendsto (fun τ => exp τ * 1 * dn κ τ) atTop (𝓝 0) := (small_age κ).vanish (small_one κ) (p_grows κ).1
      simp only [mul_one] at h
      exact h.comp (at_top κ)
    have x2 : Tendsto (fun x => exp (at' κ x) * exp (at' κ x) * Fz κ (at' κ x)) atTop (𝓝 0) := by
      have h : Tendsto (fun τ => exp τ * exp τ * Fz κ τ) atTop (𝓝 0) := by
        have i := (small_age κ).mul_int (small_age κ)
        refine squeeze_zero (fun τ => mul_nonneg (by positivity) (F_pos κ τ).le) (fun τ => ?_) (tail_top i)
        unfold Fz tail; rw [← integral_const_mul]
        refine setIntegral_mono_on (((small_one κ).int.const_mul _).integrableOn) i.integrableOn measurableSet_Ioi fun y hy => ?_
        rw [one_mul]
        have := exp_le_exp.mpr (le_of_lt hy)
        exact mul_le_mul_of_nonneg_right (mul_le_mul this this (exp_pos _).le (exp_pos _).le) (dn_pos κ y).le
      exact h.comp (at_top κ)
    have x3 : Tendsto (fun x => exp (at' κ x) * Fz κ (at' κ x)) atTop (𝓝 0) := (eF_top κ).comp (at_top κ)
    have x4 : Tendsto (fun x => Fz κ (at' κ x)) atTop (𝓝 0) := (F_top κ).comp (at_top κ)
    have Qe : ∀ x, QQ (eps κ) x = eps κ * (exp (at' κ x) - exp κ) := fun x => by
      have := age_sub κ x; unfold at'; rw [this]; field_simp
    have y1 : Tendsto (fun x => QQ (eps κ) x * dz κ x) atTop (𝓝 0) := by
      have := (x1.sub ((dz_top κ).const_mul (exp κ))).const_mul (eps κ)
      simp only [mul_zero, sub_zero] at this
      exact this.congr fun x => by rw [Qe]; ring
    have y2 : Tendsto (fun x => QQ (eps κ) x ^ 2 * fz κ x) atTop (𝓝 0) := by
      have := ((x2.sub (x3.const_mul (2 * exp κ))).add (x4.const_mul (exp κ ^ 2))).const_mul (eps κ)
      simp only [mul_zero, sub_zero, add_zero] at this
      exact this.congr fun x => by rw [Qe]; unfold fz; field_simp; ring
    have := ((((fz_top κ).add (y1.sub y2)).div_const 2).sub (((Qf_top κ).const_mul (eps κ * 0.3)).sub ((fz_top κ).const_mul (eps κ * 0.02)))).sub (Yz_top κ)
    simp only [mul_zero, sub_zero, add_zero, zero_div] at this
    exact this.congr fun x => by rw [mz_eq]; ring
  have key := nonneg_of_falls (fun x _ => d x) (fun x hx => ?_) l (a := z)
  · have hf := fz_pos κ z
    unfold D0; rw [div_le_iff₀ hf]
    have e : ((1 + QQ (eps κ) z * (Hz κ z - QQ (eps κ) z)) / 2 - eps κ * (0.3 * QQ (eps κ) z - 0.02)) * fz κ z =
        (fz κ z + QQ (eps κ) z * mz κ z) / 2 - eps κ * (0.3 * QQ (eps κ) z - 0.02) * fz κ z := by
      rw [mz_eq]; unfold Hz; field_simp
    rw [e]; linarith
  · have hf := fz_pos κ x
    have e : dz κ x = Hz κ x * fz κ x := by unfold Hz; field_simp
    rw [e]
    have : 0.8 * QQ (eps κ) x * (Hz κ x * fz κ x) - QQ (eps κ) x ^ 2 * fz κ x - 0.3 * tt (eps κ) x * fz κ x - 0.02 * (Hz κ x * fz κ x) =
      (0.8 * QQ (eps κ) x * Hz κ x - (QQ (eps κ) x ^ 2 + 0.3 * tt (eps κ) x + 0.02 * Hz κ x)) * fz κ x := by ring
    rw [this]
    exact mul_nonpos_of_nonneg_of_nonpos hε.le (mul_nonpos_of_nonpos_of_nonneg (by linarith [h x hx]) hf.le)

end Surpyval.GammaRunningScaled
