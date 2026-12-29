import SurpyvalProofs.GammaRunningSmall

/-!
# From the left and from the right: Lemma 8's inequality without integrals

For Theorem 19 of `docs/proofs/gamma_beta_gompertz.rst`, shapes from 2 on. `τ` is the log of the age, `W = τ - s e^τ` less its mean, `e` the tilt of Lemma 8 at the age `e^τ`. `Uz` is the difference of the two sides of (ii) times the chance above `τ`. Its slope is
`dn (Δ² - e)` with `Δ` the mean of `W` above `τ` less `W`.

`left_start`, `left_step`: it is at least `B dn` for a `B` with `B' + (k - e^τ) B ≤ W² - e`, from `-∞` on or from one `τ` to the next. `right_nonneg`: beyond it is not below 0 if `Δ² - e` falls wherever it is 0. `tilted_of_U` is what Lemma 8 asks for.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaRunningLeftRight

open GammaDirectLaw GammaDirectDigamma GammaDirectScale GammaDirectSlopes GammaBetaGompertzExists GammaDirectRunning GammaBetaGompertzTilts GammaDirectUnit GammaRunningSmall

variable (κ s α lam : ℝ)

/-- `log X - s X` less its mean. -/
noncomputable def Wo (τ : ℝ) : ℝ := τ - s * exp τ - (psi (exp κ) - s * exp κ)

/-- The tilt at the age `e^τ`. -/
noncomputable def eo (τ : ℝ) : ℝ := tiltE (exp κ) s α lam (exp τ)

lemma small_Wo : Small κ (Wo κ s) := by
  have h := ((small_time κ).add ((small_age κ).smul (-s))).add ((small_one κ).smul (-(psi (exp κ) - s * exp κ)))
  convert h using 2 with τ
  unfold Wo; ring

lemma small_eo : Small κ (eo κ s α lam) := by
  have h := (((small_one κ).smul (dpsi κ - 2 * s + α * psi (exp κ) + lam * exp κ)).add ((small_age κ).smul (s ^ 2 - lam))).add ((small_time κ).smul (-α))
  convert h using 2 with τ
  unfold eo tiltE dpsi; rw [log_exp]; ring

lemma W_slope (τ : ℝ) : HasDerivAt (Wo κ s) (1 - s * exp τ) τ :=
  (((hasDerivAt_id τ).sub ((hasDerivAt_exp τ).const_mul s)).sub_const _).congr_deriv (by ring)

lemma e_slope (τ : ℝ) : HasDerivAt (eo κ s α lam) ((s ^ 2 - lam) * exp τ - α) τ := by
  have h : eo κ s α lam = fun τ => (s ^ 2 - lam) * exp τ - α * τ + (dpsi κ - 2 * s + α * psi (exp κ) + lam * exp κ) := by
    funext τ; unfold eo tiltE dpsi; rw [log_exp]; ring
  rw [h]
  exact ((((hasDerivAt_exp τ).const_mul _).sub ((hasDerivAt_id τ).const_mul α)).add_const _).congr_deriv (by ring)

/-- `∫ W`, `∫ W²` and `∫ e` above `τ`. -/
noncomputable def V1 (τ : ℝ) : ℝ := tail κ (Wo κ s) τ
noncomputable def V2 (τ : ℝ) : ℝ := tail κ (fun τ => Wo κ s τ * Wo κ s τ) τ
noncomputable def E1 (τ : ℝ) : ℝ := tail κ (eo κ s α lam) τ

noncomputable def Uz (τ : ℝ) : ℝ := E1 κ s α lam τ - V2 κ s τ + V1 κ s τ ^ 2 / Fz κ τ

/-- The mean of `W` above `τ`, less `W`. -/
noncomputable def Del (τ : ℝ) : ℝ := V1 κ s τ / Fz κ τ - Wo κ s τ

/-- The hazard of the log of the age. -/
noncomputable def haz (τ : ℝ) : ℝ := dn κ τ / Fz κ τ

lemma haz_pos (τ : ℝ) : 0 < haz κ τ := div_pos (dn_pos κ τ) (F_pos κ τ)

lemma V1_slope (τ : ℝ) : HasDerivAt (V1 κ s) (-(Wo κ s τ * dn κ τ)) τ := tail_slope (small_Wo κ s).1 (small_Wo κ s).int τ

lemma V2_slope (τ : ℝ) : HasDerivAt (V2 κ s) (-(Wo κ s τ * Wo κ s τ * dn κ τ)) τ :=
  tail_slope ((small_Wo κ s).1.mul (small_Wo κ s).1) ((small_Wo κ s).mul_int (small_Wo κ s)) τ

lemma E1_slope (τ : ℝ) : HasDerivAt (E1 κ s α lam) (-(eo κ s α lam τ * dn κ τ)) τ := tail_slope (small_eo κ s α lam).1 (small_eo κ s α lam).int τ

lemma U_slope (τ : ℝ) : HasDerivAt (Uz κ s α lam) (dn κ τ * (Del κ s τ ^ 2 - eo κ s α lam τ)) τ := by
  have hF := (F_pos κ τ).ne'
  refine (((E1_slope κ s α lam τ).sub (V2_slope κ s τ)).add (((V1_slope κ s τ).pow 2).div (F_slope κ τ) hF)).congr_deriv ?_
  simp only [Pi.pow_apply]
  unfold Del; push_cast; field_simp; ring

lemma Del_slope (τ : ℝ) : HasDerivAt (Del κ s) (haz κ τ * Del κ s τ - (1 - s * exp τ)) τ := by
  have hF := (F_pos κ τ).ne'
  refine (((V1_slope κ s τ).div (F_slope κ τ) hF).sub (W_slope κ s τ)).congr_deriv ?_
  unfold Del haz; field_simp; ring

/-! ## The means over all ages -/

lemma mean_one : (∫ τ, 1 * dn κ τ) = 1 := by have := whole_one κ κ; unfold cutOn at this; rwa [setIntegral_univ] at this

variable {κ} in
lemma whole_lin {V W : ℝ → ℝ} (i : Integrable fun τ => V τ * dn κ τ) (j : Integrable fun τ => W τ * dn κ τ) (a b : ℝ) :
    (∫ τ, (a * V τ + b * W τ) * dn κ τ) = a * (∫ τ, V τ * dn κ τ) + b * ∫ τ, W τ * dn κ τ := by
  rw [← integral_const_mul, ← integral_const_mul, ← integral_add (i.const_mul a) (j.const_mul b)]
  exact integral_congr_ae (Eventually.of_forall fun τ => by simp only; ring)

/-- `∫ (e - W²) = 0`. -/
lemma total_zero : (∫ τ, (fun τ => eo κ s α lam τ + -1 * (Wo κ s τ * Wo κ s τ)) τ * dn κ τ) = 0 := by
  have hk := (exp_pos κ).ne'
  -- by the limits of what is known above `τ`
  have i1 := (small_one κ).int; have it := (small_time κ).int; have ia := (small_age κ).int
  have itt := (small_time κ).mul_int (small_time κ); have ita := (small_time κ).mul_int (small_age κ); have iaa := (small_age κ).mul_int (small_age κ)
  have F := F_bot κ
  have G := dn_bot κ
  have X := tendsto_exp_atBot
  have L := tail_bot it
  rw [total_time] at L
  have L2 := tail_bot itt
  rw [total_square] at L2
  have G1 : Tendsto (fun z => z * dn κ z) atBot (𝓝 0) := by simpa using (small_time κ).vanish (small_one κ) (p_grows κ).2
  have A : Tendsto (tail κ exp) atBot (𝓝 (exp κ)) := by
    have h : tail κ exp = fun z => exp κ * Fz κ z + dn κ z := funext (tail_age κ)
    rw [h]; have := (F.const_mul (exp κ)).add G; rwa [mul_one, add_zero] at this
  have TA : Tendsto (tail κ fun τ => τ * exp τ) atBot (𝓝 (exp κ * psi (exp κ) + 1)) := by
    have h : (tail κ fun τ => τ * exp τ) = fun z => exp κ * Lz κ z + Fz κ z + z * dn κ z := funext (tail_time_age κ)
    rw [h]; have := ((L.const_mul (exp κ)).add F).add G1; rwa [add_zero] at this
  have AA : Tendsto (tail κ fun τ => exp τ * exp τ) atBot (𝓝 ((exp κ + 1) * exp κ)) := by
    have h : (tail κ fun τ => exp τ * exp τ) = fun z => (exp κ + 1) * (exp κ * Fz κ z + dn κ z) + exp z * dn κ z := funext (tail_age_square κ)
    rw [h]; have := (((F.const_mul (exp κ)).add G).const_mul (exp κ + 1)).add (X.mul G)
    rwa [mul_one, add_zero, zero_mul, add_zero] at this
  have w1 := tendsto_nhds_unique (tail_bot ia) A
  have w2 := tendsto_nhds_unique (tail_bot ita) TA
  have w3 := tendsto_nhds_unique (tail_bot iaa) AA
  have w4 := total_time κ
  have w5 := total_square κ
  have w6 := mean_one κ
  simp only at w1 w2 w3 w4 w5 w6
  set c := psi (exp κ) - s * exp κ with hc
  have e : (fun τ => (fun τ => eo κ s α lam τ + -1 * (Wo κ s τ * Wo κ s τ)) τ * dn κ τ) = fun τ =>
      (1 * (1 * ((dpsi κ - 2 * s + α * psi (exp κ) + lam * exp κ - c ^ 2) * 1 + (s ^ 2 - lam - 2 * s * c) * exp τ) + 1 * ((2 * c - α) * τ + -1 * (τ * τ)))
        + 1 * (2 * s * (τ * exp τ) + -(s ^ 2) * (exp τ * exp τ))) * dn κ τ := by
    funext τ; simp only; unfold eo tiltE Wo dpsi; rw [log_exp, ← hc]; ring
  have j1 := lin_int i1 ia (dpsi κ - 2 * s + α * psi (exp κ) + lam * exp κ - c ^ 2) (s ^ 2 - lam - 2 * s * c)
  have j2 := lin_int it itt (2 * c - α) (-1)
  have j3 := lin_int ita iaa (2 * s) (-(s ^ 2))
  rw [e, whole_lin (lin_int j1 j2 1 1) j3, whole_lin j1 j2, whole_lin i1 ia, whole_lin it itt, whole_lin ita iaa, w1, w2, w3, w4, w5, w6, hc]
  ring

/-! ## From the left -/

/-- `∫ (W² - e)` up to `τ`. -/
noncomputable def Al (τ : ℝ) : ℝ := E1 κ s α lam τ - V2 κ s τ

lemma A_slope (τ : ℝ) : HasDerivAt (Al κ s α lam) ((Wo κ s τ ^ 2 - eo κ s α lam τ) * dn κ τ) τ :=
  ((E1_slope κ s α lam τ).sub (V2_slope κ s τ)).congr_deriv (by ring)

lemma A_bot : Tendsto (Al κ s α lam) atBot (𝓝 0) := by
  have iW := (small_Wo κ s).mul_int (small_Wo κ s)
  have ie := (small_eo κ s α lam).int
  have t1 := tail_bot ie; have t2 := tail_bot iW
  have z := total_zero κ s α lam
  have e : (fun τ => (fun τ => eo κ s α lam τ + -1 * (Wo κ s τ * Wo κ s τ)) τ * dn κ τ) = fun τ => (1 * eo κ s α lam τ + -1 * (Wo κ s τ * Wo κ s τ)) * dn κ τ := by funext τ; simp only; ring
  rw [e, whole_lin ie iW] at z
  have := t1.sub t2
  rw [show (∫ τ, eo κ s α lam τ * dn κ τ) - (∫ τ, Wo κ s τ * Wo κ s τ * dn κ τ) = 0 by linarith] at this
  exact this

/-- `A ≥ B dn` is kept where `B' + (k - e^τ) B ≤ W² - e`. -/
theorem left_step {τ0 τc : ℝ} {B B' : ℝ → ℝ} (d : ∀ τ, τ0 ≤ τ → τ ≤ τc → HasDerivAt B (B' τ) τ) (h : ∀ τ, τ0 ≤ τ → τ ≤ τc → B' τ + (exp κ - exp τ) * B τ ≤ Wo κ s τ ^ 2 - eo κ s α lam τ)
    (h0 : B τ0 * dn κ τ0 ≤ Al κ s α lam τ0) {τ : ℝ} (h1 : τ0 ≤ τ) (hτ : τ ≤ τc) : B τ * dn κ τ ≤ Al κ s α lam τ := by
  set G : ℝ → ℝ := fun τ => Al κ s α lam τ - B τ * dn κ τ with hG
  have dG : ∀ x, τ0 ≤ x → x ≤ τc → HasDerivAt G ((Wo κ s x ^ 2 - eo κ s α lam x - (B' x + (exp κ - exp x) * B x)) * dn κ x) x := fun x hx hx' =>
    ((A_slope κ s α lam x).sub ((d x hx hx').mul (dn_slope κ x))).congr_deriv (by ring)
  have mono : MonotoneOn G (Icc τ0 τc) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc τ0 τc) (fun x hx => (dG x hx.1 hx.2).continuousAt.continuousWithinAt) (fun x hx => ?_) fun x hx => ?_
    · rw [interior_Icc] at hx; exact (dG x hx.1.le hx.2.le).differentiableAt.differentiableWithinAt
    · rw [interior_Icc] at hx; rw [(dG x hx.1.le hx.2.le).deriv]
      exact mul_nonneg (by linarith [h x hx.1.le hx.2.le]) (dn_pos κ x).le
  have := mono (left_mem_Icc.mpr (h1.trans hτ)) ⟨h1, hτ⟩ h1
  simp only [hG] at this; linarith

/-- The same from `-∞` on. -/
theorem left_start {τc : ℝ} {B B' : ℝ → ℝ} (d : ∀ τ ≤ τc, HasDerivAt B (B' τ) τ) (h : ∀ τ ≤ τc, B' τ + (exp κ - exp τ) * B τ ≤ Wo κ s τ ^ 2 - eo κ s α lam τ)
    (l : Tendsto (fun τ => B τ * dn κ τ) atBot (𝓝 0)) {τ : ℝ} (hτ : τ ≤ τc) : B τ * dn κ τ ≤ Al κ s α lam τ := by
  set G : ℝ → ℝ := fun τ => Al κ s α lam τ - B τ * dn κ τ with hG
  have dG : ∀ x ≤ τc, HasDerivAt G ((Wo κ s x ^ 2 - eo κ s α lam x - (B' x + (exp κ - exp x) * B x)) * dn κ x) x := fun x hx =>
    ((A_slope κ s α lam x).sub ((d x hx).mul (dn_slope κ x))).congr_deriv (by ring)
  have mono : MonotoneOn G (Iic τc) := by
    refine monotoneOn_of_deriv_nonneg (convex_Iic τc) (fun x hx => (dG x hx).continuousAt.continuousWithinAt) (fun x hx => ?_) fun x hx => ?_
    · rw [interior_Iic] at hx; exact (dG x hx.le).differentiableAt.differentiableWithinAt
    · rw [interior_Iic] at hx; rw [(dG x hx.le).deriv]
      exact mul_nonneg (by linarith [h x hx.le]) (dn_pos κ x).le
  have lim : Tendsto G atBot (𝓝 0) := by have := (A_bot κ s α lam).sub l; rwa [sub_zero] at this
  have G0 : 0 ≤ G τ := by
    refine le_of_tendsto lim ?_
    filter_upwards [eventually_le_atBot τ] with x hx using mono (hx.trans hτ) hτ hx
  simp only [hG] at G0; linarith

/-- **From the left.** `U ≥ A`. -/
theorem left_nonneg {τ : ℝ} (h : 0 ≤ Al κ s α lam τ) : 0 ≤ Uz κ s α lam τ := by
  have p2 : 0 ≤ V1 κ s τ ^ 2 / Fz κ τ := div_nonneg (sq_nonneg _) (F_pos κ τ).le
  unfold Al at h; unfold Uz; linarith

/-! ## From the right -/

/-- **From the right.** -/
theorem right_nonneg {τc : ℝ} (h0 : 0 ≤ Uz κ s α lam τc)
    (h : ∀ τ, τc < τ → Del κ s τ ^ 2 = eo κ s α lam τ → 2 * Del κ s τ * (haz κ τ * Del κ s τ - (1 - s * exp τ)) < (s ^ 2 - lam) * exp τ - α) {τ : ℝ} (hτ : τc ≤ τ) : 0 ≤ Uz κ s α lam τ := by
  by_contra hn
  rw [not_le] at hn
  have cont : Continuous (Uz κ s α lam) := continuous_iff_continuousAt.mpr fun z => (U_slope κ s α lam z).continuousAt
  have hτ' : τc < τ := lt_of_le_of_ne hτ fun e => absurd hn (by rw [← e]; exact not_lt.mpr h0)
  have low : Tendsto (fun z => E1 κ s α lam z - V2 κ s z) atTop (𝓝 0) := by
    have := (tail_top (small_eo κ s α lam).int).sub (tail_top ((small_Wo κ s).mul_int (small_Wo κ s)))
    rw [sub_zero] at this; exact this
  obtain ⟨b, hb1, hb2⟩ := ((low.eventually (lt_mem_nhds hn)).and (eventually_gt_atTop τ)).exists
  have hb : Uz κ s α lam τ < Uz κ s α lam b := by
    refine lt_of_lt_of_le hb1 ?_
    have : 0 ≤ V1 κ s b ^ 2 / Fz κ b := div_nonneg (sq_nonneg _) (F_pos κ b).le
    unfold Uz; linarith
  obtain ⟨c, hc, hmin⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr (hτ.trans hb2.le)) cont.continuousOn
  have hz : τ ∈ Icc τc b := ⟨hτ, hb2.le⟩
  have hca : τc ≠ c := fun e => absurd (hmin hz) (by rw [← e]; exact not_le.mpr (hn.trans_le h0))
  have hcb : c ≠ b := fun e => absurd (hmin hz) (by rw [e]; exact not_le.mpr hb)
  have hc1 := lt_of_le_of_ne hc.1 hca
  have loc : IsLocalMin (Uz κ s α lam) c := hmin.isLocalMin (Icc_mem_nhds hc1 (lt_of_le_of_ne hc.2 hcb))
  have zero := loc.hasDerivAt_eq_zero (U_slope κ s α lam c)
  have g1 : Del κ s c ^ 2 = eo κ s α lam c := by
    rcases mul_eq_zero.mp zero with h | h
    · exact absurd h (dn_pos κ c).ne'
    · linarith
  have dN : deriv (Uz κ s α lam) = fun z => dn κ z * (Del κ s z ^ 2 - eo κ s α lam z) := funext fun z => (U_slope κ s α lam z).deriv
  have two : HasDerivAt (deriv (Uz κ s α lam)) (dn κ c * (2 * Del κ s c * (haz κ c * Del κ s c - (1 - s * exp c)) - ((s ^ 2 - lam) * exp c - α))) c := by
    rw [dN]
    refine ((dn_slope κ c).mul (((Del_slope κ s c).pow 2).sub (e_slope κ s α lam c))).congr_deriv ?_
    simp only [Pi.pow_apply, Pi.sub_apply]
    rw [g1]; push_cast; ring
  have neg : deriv (deriv (Uz κ s α lam)) c < 0 := by
    rw [two.deriv]
    exact mul_neg_of_pos_of_neg (dn_pos κ c) (by linarith [h c hc1 g1])
  have top : IsLocalMax (Uz κ s α lam) c := isLocalMax_of_deriv_deriv_neg neg loc.deriv_eq_zero cont.continuousAt
  have flat : Uz κ s α lam =ᶠ[𝓝 c] fun _ => Uz κ s α lam c := by filter_upwards [loc, top] with x h1 h2 using le_antisymm h2 h1
  have : deriv (deriv (Uz κ s α lam)) c = 0 := by
    rw [flat.deriv.deriv_eq]; simp
  linarith

/-! ## Lemma 8's conditions -/

/-- `Uz ≥ 0` everywhere is (ii). -/
theorem tilted_of_U (he : ∀ τ, 0 < eo κ s α lam τ) (h : ∀ τ, 0 ≤ Uz κ s α lam τ) : Tilted (exp κ) s := by
  refine ⟨α, lam, fun x hx => ?_, fun q hq => ?_⟩
  · have := he (log x); unfold eo at this; rwa [exp_log hx] at this
  · obtain ⟨z, rfl⟩ : ∃ z, q = exp z := ⟨log q, (exp_log hq).symm⟩
    have hF := F_pos κ z
    have iW := (small_Wo κ s).int; have i1 := (small_one κ).int
    have iWW := (small_Wo κ s).mul_int (small_Wo κ s)
    set c := psi (exp κ) - s * exp κ with hc
    have m1 : condMean (exp κ) (exp z) (fun x => log x - s * x) = V1 κ s z / Fz κ z + c := by
      rw [mean_eq]
      have e : (fun τ => (fun x => log x - s * x) (exp τ)) = fun τ => 1 * Wo κ s τ + c * 1 := by funext τ; simp only [log_exp]; unfold Wo; ring
      rw [e, tail_lin iW i1]
      have : tail κ (fun _ => 1) z = Fz κ z := rfl
      rw [this]; unfold V1; field_simp
    have m2 : condVar (exp κ) (exp z) (fun x => log x - s * x) = (V2 κ s z - V1 κ s z ^ 2 / Fz κ z) / Fz κ z := by
      unfold condVar; rw [m1, mean_eq]
      set m := V1 κ s z / Fz κ z with hm
      have e : (fun τ => ((fun x => log x - s * x) (exp τ) - (m + c)) ^ 2) = fun τ => 1 * (1 * (Wo κ s τ * Wo κ s τ) + -(2 * m) * Wo κ s τ) + m ^ 2 * 1 := by
        funext τ; simp only [log_exp]; unfold Wo; ring
      rw [e, tail_lin (lin_int iWW iW 1 (-(2 * m))) i1, tail_lin iWW iW]
      have h1 : tail κ (fun _ => 1) z = Fz κ z := rfl
      have h2 : tail κ (Wo κ s) z = m * Fz κ z := by rw [hm, div_mul_cancel₀ _ hF.ne']; rfl
      have h3 : V1 κ s z ^ 2 / Fz κ z = m ^ 2 * Fz κ z := by rw [hm]; field_simp
      rw [h1, h2, h3]; unfold V2; ring
    have m3 : condMean (exp κ) (exp z) (tiltE (exp κ) s α lam) = E1 κ s α lam z / Fz κ z := by rw [mean_eq]; rfl
    rw [m2, m3]
    have := h z
    unfold Uz at this
    exact div_le_div_of_nonneg_right (by linarith) hF.le

end Surpyval.GammaRunningLeftRight

#print axioms Surpyval.GammaRunningLeftRight.right_nonneg
#print axioms Surpyval.GammaRunningLeftRight.tilted_of_U
