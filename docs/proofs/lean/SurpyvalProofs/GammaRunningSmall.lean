import SurpyvalProofs.GammaBetaGompertzTilts
import SurpyvalProofs.GammaDirectUnit

/-!
# Shapes up to 2: the inequality of Lemma 8, by hand

Part 1 of the proof of Theorem 19 of `docs/proofs/gamma_beta_gompertz.rst`. For a shape `k` up to 2 the numbers `α = 0` and `λ = (2 s - ψ') / k` do what Lemma 8 asks, for every `s`. No computation is needed.

The log of the age, `τ`, has the density `dn`, with `e^τ` for the age `x`. Above `z` its integrals are `Fz` (the chance), `Lz` and `L2z` (of `τ` and `τ²`), `Qz` (of `τ - z`) and `Mz` (of `e^τ - e^z`). The least over `s` of the difference of the two sides of (ii), times the
chance, is `Nz`. It tends to 0 on both sides, and its slope is `dn (1 - g) / k²` with `g = e^z (k ψ' - 1 + y²)`, `y = (k Qz + Fz) / Mz - 1`. Where `g = 1` it rises, as `Mz < 2 Fz`: so `Nz` has no lowest point inside, and is not below 0.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaRunningSmall

open GammaDirectLaw GammaDirectDigamma GammaDirectScale GammaDirectSlopes GammaBetaGompertzExists GammaDirectRunning GammaBetaGompertzTilts GammaDirectUnit

/-! ## The density of the log of the age, and what is integrable -/

/-- The density of the log of an age of the Gamma law with the shape `e^κ` and the rate 1. -/
noncomputable def dn (κ τ : ℝ) : ℝ := exp (gOf κ κ τ)

lemma dn_pos (κ τ : ℝ) : 0 < dn κ τ := exp_pos _

lemma e_eq (κ τ : ℝ) : eOf κ κ τ = exp τ - exp κ := by
  unfold eOf
  rw [mul_sub, ← exp_add, mul_one, add_sub_cancel]

lemma continuous_dn (κ : ℝ) : Continuous (dn κ) := (continuous_gOf κ κ).rexp

lemma dn_slope (κ τ : ℝ) : HasDerivAt (dn κ) ((exp κ - exp τ) * dn κ τ) τ := by
  have h : HasDerivAt (gOf κ κ) (-(exp κ * ((exp (τ - κ) - 1) * 1))) τ := by
    unfold gOf pOf
    exact (((hasDerivAt_phi (τ - κ)).comp τ ((hasDerivAt_id τ).sub_const κ)).const_mul (exp κ)).const_sub _
  have e := e_eq κ τ
  unfold eOf at e
  have h2 := h.exp
  rw [mul_one, e] at h2
  exact h2.congr_deriv (by unfold dn; ring)

/-- `W` is at most a number times `1 + P`. -/
def Small (κ : ℝ) (W : ℝ → ℝ) : Prop := Continuous W ∧ ∃ C, 0 ≤ C ∧ ∀ τ, |W τ| ≤ C * (1 + pOf κ κ τ)

lemma small_one (κ : ℝ) : Small κ fun _ => 1 := ⟨continuous_const, 1, zero_le_one, fun τ => by have := pOf_nonneg κ κ τ; rw [abs_one]; linarith⟩

lemma Small.add {κ : ℝ} {V W : ℝ → ℝ} (h : Small κ V) (g : Small κ W) : Small κ fun τ => V τ + W τ := by
  obtain ⟨c, C, h0, hC⟩ := h; obtain ⟨d, D, d0, hD⟩ := g
  exact ⟨c.add d, C + D, by positivity, fun τ => (abs_add_le _ _).trans (by linarith [hC τ, hD τ])⟩

lemma Small.smul {κ : ℝ} {W : ℝ → ℝ} (h : Small κ W) (a : ℝ) : Small κ fun τ => a * W τ := by
  obtain ⟨c, C, h0, hC⟩ := h
  exact ⟨c.const_mul a, |a| * C, by positivity, fun τ => by rw [abs_mul, mul_assoc]; exact mul_le_mul_of_nonneg_left (hC τ) (abs_nonneg a)⟩

lemma small_gOne (a b κ : ℝ) : Small κ (gOne a b κ κ) := by
  obtain ⟨C, hC, h⟩ := slopes_le a b κ
  exact ⟨continuous_gOne _ _ _ _, C, by linarith, fun τ => (h κ κ τ le_rfl).1⟩

lemma g_time (κ τ : ℝ) : gOne 1 1 κ κ τ = exp κ * (τ - psi (exp κ)) := by
  unfold gOne beta pOf eOf phi; rw [log_exp]; ring

lemma g_age (κ τ : ℝ) : gOne 0 1 κ κ τ = exp τ - exp κ := by unfold gOne; rw [e_eq]; ring

lemma small_time (κ : ℝ) : Small κ fun τ => τ := by
  have h := ((small_gOne 1 1 κ).smul (exp (-κ))).add ((small_one κ).smul (psi (exp κ)))
  convert h using 2 with τ
  rw [g_time, ← mul_assoc, ← exp_add]; simp

lemma small_age (κ : ℝ) : Small κ fun τ => exp τ := by
  have h := (small_gOne 0 1 κ).add ((small_one κ).smul (exp κ))
  convert h using 2 with τ
  rw [g_age]; ring

lemma Small.mul_int {κ : ℝ} {V W : ℝ → ℝ} (h : Small κ V) (g : Small κ W) : Integrable fun τ => V τ * W τ * dn κ τ := by
  obtain ⟨c, C, h0, hC⟩ := h; obtain ⟨d, D, d0, hD⟩ := g
  refine integrable_cut (C := C * D) (c.mul d) fun τ => ?_
  have p := pOf_nonneg κ κ τ
  show |V τ * W τ| ≤ _
  rw [abs_mul]
  calc |V τ| * |W τ| ≤ (C * (1 + pOf κ κ τ)) * (D * (1 + pOf κ κ τ)) := mul_le_mul (hC τ) (hD τ) (abs_nonneg _) (by positivity)
    _ = C * D * (1 + pOf κ κ τ) ^ 2 := by ring
    _ ≤ C * D * (1 + pOf κ κ τ) ^ 3 := mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (by linarith) (by norm_num)) (by positivity)

lemma Small.int {κ : ℝ} {W : ℝ → ℝ} (h : Small κ W) : Integrable fun τ => W τ * dn κ τ := by
  simpa using h.mul_int (small_one κ)

/-! ## Integrals above `z` -/

noncomputable def tail (κ : ℝ) (W : ℝ → ℝ) (z : ℝ) : ℝ := ∫ τ in Ioi z, W τ * dn κ τ

lemma tail_slope {κ : ℝ} {W : ℝ → ℝ} (hW : Continuous W) (i : Integrable fun τ => W τ * dn κ τ) (z : ℝ) : HasDerivAt (tail κ W) (-(W z * dn κ z)) z := by
  have c : Continuous fun τ => W τ * dn κ τ := hW.mul (continuous_dn κ)
  have e : tail κ W = fun y => (∫ τ in Ioi z, W τ * dn κ τ) - ∫ τ in z..y, W τ * dn κ τ := by
    funext y; unfold tail
    have := intervalIntegral.integral_interval_add_Ioi (a := z) (b := y) i.integrableOn i.integrableOn
    linarith
  rw [e]
  exact (intervalIntegral.integral_hasDerivAt_right i.intervalIntegrable (c.stronglyMeasurableAtFilter _ _) c.continuousAt).const_sub _

lemma tail_top {κ : ℝ} {W : ℝ → ℝ} (i : Integrable fun τ => W τ * dn κ τ) : Tendsto (tail κ W) atTop (𝓝 0) := by
  have h := intervalIntegral_tendsto_integral_Ioi 0 i.integrableOn tendsto_id
  have e : tail κ W = fun y => (∫ τ in Ioi 0, W τ * dn κ τ) - ∫ τ in (0 : ℝ)..y, W τ * dn κ τ := by
    funext y; unfold tail
    have := intervalIntegral.integral_interval_add_Ioi (a := 0) (b := y) i.integrableOn i.integrableOn
    linarith
  rw [e]; simpa using h.const_sub (∫ τ in Ioi 0, W τ * dn κ τ)

lemma tail_bot {κ : ℝ} {W : ℝ → ℝ} (i : Integrable fun τ => W τ * dn κ τ) : Tendsto (tail κ W) atBot (𝓝 (∫ τ, W τ * dn κ τ)) := by
  have h := intervalIntegral_tendsto_integral_Iic 0 i.integrableOn tendsto_id
  have e : tail κ W = fun y => (∫ τ in Ioi 0, W τ * dn κ τ) + ∫ τ in y..0, W τ * dn κ τ := by
    funext y; unfold tail
    have := intervalIntegral.integral_interval_add_Ioi (a := y) (b := 0) i.integrableOn i.integrableOn
    linarith
  have s : (∫ τ, W τ * dn κ τ) = (∫ τ in Ioi 0, W τ * dn κ τ) + ∫ τ in Iic 0, W τ * dn κ τ := by
    rw [add_comm, ← setIntegral_union (Iic_disjoint_Ioi le_rfl) measurableSet_Ioi i.integrableOn i.integrableOn, Iic_union_Ioi, setIntegral_univ]
  rw [e, s]; simpa using h.const_add (∫ τ in Ioi 0, W τ * dn κ τ)

/-- An integral above `z` from a function that tends to 0. -/
lemma tail_eq {κ : ℝ} {W H : ℝ → ℝ} (i : Integrable fun τ => W τ * dn κ τ) (d : ∀ τ, HasDerivAt H (-(W τ * dn κ τ)) τ) (l : Tendsto H atTop (𝓝 0)) (z : ℝ) : tail κ W z = H z := by
  have := integral_Ioi_of_hasDerivAt_of_tendsto' (a := z) (fun τ _ => d τ) i.neg.integrableOn l
  rw [integral_neg] at this; unfold tail; linarith

/-- What falls to 0 is above 0. -/
lemma pos_of_falls {H H' : ℝ → ℝ} {a : ℝ} (d : ∀ x, a < x → HasDerivAt H (H' x) x) (n : ∀ x, a < x → H' x < 0) (l : Tendsto H atTop (𝓝 0)) {x : ℝ} (hx : a < x) : 0 < H x := by
  have anti : StrictAntiOn H (Ioi a) := strictAntiOn_of_deriv_neg (convex_Ioi a) (fun y hy => (d y hy).continuousAt.continuousWithinAt) fun y hy => by
    rw [interior_Ioi] at hy; rw [(d y hy).deriv]; exact n y hy
  have h1 : H (x + 1) < H x := anti hx (show a < x + 1 by linarith) (by linarith)
  have h0 : 0 ≤ H (x + 1) := by
    refine le_of_tendsto l ?_
    filter_upwards [eventually_ge_atTop (x + 1)] with y hy
    exact anti.antitoneOn (show a < x + 1 by linarith) (show a < y by linarith) hy
  linarith

/-! ### What vanishes at both ends -/

lemma p_grows (κ : ℝ) : Tendsto (pOf κ κ) atTop atTop ∧ Tendsto (pOf κ κ) atBot atTop := by
  have low : ∀ τ, exp κ * (|τ - κ| - 1) ≤ pOf κ κ τ := fun τ => mul_le_mul_of_nonneg_left (phi_ge_abs _) (exp_pos κ).le
  constructor
  · refine tendsto_atTop_mono low (Tendsto.const_mul_atTop (exp_pos κ) (tendsto_atTop_add_const_right _ _ (tendsto_abs_atTop_atTop.comp (tendsto_atTop_add_const_right _ _ tendsto_id))))
  · refine tendsto_atTop_mono low (Tendsto.const_mul_atTop (exp_pos κ) (tendsto_atTop_add_const_right _ _ (tendsto_abs_atBot_atTop.comp (tendsto_atBot_add_const_right _ _ tendsto_id))))

lemma Small.vanish {κ : ℝ} {V W : ℝ → ℝ} (h : Small κ V) (g : Small κ W) {l : Filter ℝ} (hl : Tendsto (pOf κ κ) l atTop) : Tendsto (fun τ => V τ * W τ * dn κ τ) l (𝓝 0) := by
  obtain ⟨-, C, h0, hC⟩ := h; obtain ⟨-, D, d0, hD⟩ := g
  have t : Tendsto (fun t : ℝ => C * D * exp (1 - log (bigN (exp κ))) * (t ^ 2 * exp (-t))) atTop (𝓝 0) := by
    simpa using (tendsto_pow_mul_exp_neg_atTop_nhds_zero 2).const_mul (C * D * exp (1 - log (bigN (exp κ))))
  refine squeeze_zero_norm (fun τ => ?_) (t.comp (tendsto_atTop_add_const_left _ 1 hl))
  have p := pOf_nonneg κ κ τ
  have e : exp (1 - log (bigN (exp κ))) * exp (-(1 + pOf κ κ τ)) = dn κ τ := by unfold dn gOf; rw [← exp_add]; congr 1; ring
  rw [norm_eq_abs, abs_mul, abs_mul, abs_of_pos (dn_pos κ τ)]
  calc |V τ| * |W τ| * dn κ τ ≤ (C * (1 + pOf κ κ τ)) * (D * (1 + pOf κ κ τ)) * dn κ τ :=
        mul_le_mul_of_nonneg_right (mul_le_mul (hC τ) (hD τ) (abs_nonneg _) (by positivity)) (dn_pos κ τ).le
    _ = _ := by simp only [Function.comp]; rw [← e]; ring

variable (κ : ℝ)

lemma dn_top : Tendsto (dn κ) atTop (𝓝 0) := by simpa using (small_one κ).vanish (small_one κ) (p_grows κ).1

lemma dn_bot : Tendsto (dn κ) atBot (𝓝 0) := by simpa using (small_one κ).vanish (small_one κ) (p_grows κ).2

/-! ## The four integrals -/

noncomputable def Fz (z : ℝ) : ℝ := tail κ (fun _ => 1) z
noncomputable def Lz (z : ℝ) : ℝ := tail κ (fun τ => τ) z
noncomputable def L2z (z : ℝ) : ℝ := tail κ (fun τ => τ * τ) z
noncomputable def Qz (z : ℝ) : ℝ := Lz κ z - z * Fz κ z
noncomputable def Mz (z : ℝ) : ℝ := (exp κ - exp z) * Fz κ z + dn κ z

lemma F_slope (z : ℝ) : HasDerivAt (Fz κ) (-dn κ z) z :=
  (tail_slope (small_one κ).1 (small_one κ).int z).congr_deriv (by ring)

lemma L_slope (z : ℝ) : HasDerivAt (Lz κ) (-(z * dn κ z)) z := tail_slope (small_time κ).1 (small_time κ).int z

lemma L2_slope (z : ℝ) : HasDerivAt (L2z κ) (-(z * z * dn κ z)) z := tail_slope (by fun_prop) ((small_time κ).mul_int (small_time κ)) z

lemma Q_slope (z : ℝ) : HasDerivAt (Qz κ) (-Fz κ z) z :=
  ((L_slope κ z).sub ((hasDerivAt_id z).mul (F_slope κ z))).congr_deriv (by simp only [id]; ring)

lemma M_slope (z : ℝ) : HasDerivAt (Mz κ) (-(exp z * Fz κ z)) z :=
  ((((hasDerivAt_exp z).const_sub (exp κ)).mul (F_slope κ z)).add (dn_slope κ z)).congr_deriv (by ring)

lemma F_top : Tendsto (Fz κ) atTop (𝓝 0) := tail_top (small_one κ).int

lemma F_pos (z : ℝ) : 0 < Fz κ z := pos_of_falls (a := z - 1) (fun x _ => F_slope κ x) (fun x _ => neg_lt_zero.mpr (dn_pos κ x)) (F_top κ) (by linarith)

/-- `∫ e^τ`, above `z`, is `k F + dn`. -/
lemma tail_age (z : ℝ) : tail κ exp z = exp κ * Fz κ z + dn κ z := by
  refine tail_eq (small_age κ).int (H := fun z => exp κ * Fz κ z + dn κ z) (fun τ => ?_) ?_ z
  · exact (((F_slope κ τ).const_mul (exp κ)).add (dn_slope κ τ)).congr_deriv (by ring)
  · simpa using ((F_top κ).const_mul (exp κ)).add (dn_top κ)

lemma eF_le (z : ℝ) : exp z * Fz κ z ≤ tail κ exp z := by
  unfold Fz tail; rw [← integral_const_mul]
  refine setIntegral_mono_on (by simpa using ((small_one κ).int.const_mul (exp z)).integrableOn) (small_age κ).int.integrableOn measurableSet_Ioi fun τ hτ => ?_
  rw [one_mul]
  exact mul_le_mul_of_nonneg_right (exp_le_exp.mpr (le_of_lt hτ)) (dn_pos κ τ).le

lemma eF_top : Tendsto (fun z => exp z * Fz κ z) atTop (𝓝 0) :=
  squeeze_zero (fun z => mul_nonneg (exp_pos z).le (F_pos κ z).le) (eF_le κ) (tail_top (small_age κ).int)

lemma M_top : Tendsto (Mz κ) atTop (𝓝 0) := by
  have := (((F_top κ).const_mul (exp κ)).sub (eF_top κ)).add (dn_top κ)
  simp only [mul_zero, sub_zero, add_zero] at this
  refine this.congr fun z => ?_
  unfold Mz; ring

lemma M_pos (z : ℝ) : 0 < Mz κ z :=
  pos_of_falls (a := z - 1) (fun x _ => M_slope κ x) (fun x _ => neg_lt_zero.mpr (mul_pos (exp_pos x) (F_pos κ x))) (M_top κ) (by linarith)

lemma Q_top : Tendsto (Qz κ) atTop (𝓝 0) := by
  have h : Tendsto (fun z => z * Fz κ z) atTop (𝓝 0) := by
    refine squeeze_zero' ?_ (Eventually.of_forall fun z => ?_) (eF_top κ)
    · filter_upwards [eventually_ge_atTop 0] with z hz using mul_nonneg hz (F_pos κ z).le
    · exact mul_le_mul_of_nonneg_right (by linarith [add_one_le_exp z]) (F_pos κ z).le
  have := (tail_top (small_time κ).int).sub h
  rw [sub_zero] at this; exact this

lemma Q_pos (z : ℝ) : 0 < Qz κ z := pos_of_falls (a := z - 1) (fun x _ => Q_slope κ x) (fun x _ => neg_lt_zero.mpr (F_pos κ x)) (Q_top κ) (by linarith)

/-- The mean of `x - q` above `q` is below 2, for shapes up to 2. -/
lemma M_lt (h : exp κ ≤ 2) (z : ℝ) : Mz κ z < 2 * Fz κ z := by
  have p : ∀ x, 0 < exp x + 2 - exp κ := fun x => by linarith [exp_pos x]
  have H : 0 < Fz κ z - dn κ z / (exp z + 2 - exp κ) := by
    refine pos_of_falls (H := fun z => Fz κ z - dn κ z / (exp z + 2 - exp κ)) (H' := fun x => -(dn κ x * (exp x + 2 * (2 - exp κ)) / (exp x + 2 - exp κ) ^ 2)) (a := z - 1)
      (fun x _ => ?_) (fun x _ => ?_) ?_ (by linarith)
    · refine ((F_slope κ x).sub ((dn_slope κ x).div (((hasDerivAt_exp x).add_const 2).sub_const (exp κ)) (p x).ne')).congr_deriv ?_
      have := (p x).ne'; field_simp; ring
    · have := p x; have := dn_pos κ x; have := exp_pos x
      exact neg_lt_zero.mpr (by apply div_pos (mul_pos ‹_› (by linarith)) (by positivity))
    · have q : Tendsto (fun z => dn κ z / (exp z + 2 - exp κ)) atTop (𝓝 0) :=
        (dn_top κ).div_atTop (tendsto_atTop_add_const_right _ _ (tendsto_atTop_add_const_right _ _ tendsto_exp_atTop))
      simpa using (F_top κ).sub q
  have h1 := p z
  rw [sub_pos, div_lt_iff₀ h1] at H
  unfold Mz; nlinarith

/-- For ages from 1 on. -/
lemma dn_lt {z : ℝ} (hz : 0 < z) : dn κ z < 2 * (exp z * Fz κ z) := by
  have H : 0 < Fz κ z - dn κ z / (2 * exp z) := by
    refine pos_of_falls (H := fun z => Fz κ z - dn κ z / (2 * exp z)) (H' := fun x => -(dn κ x * (exp x + exp κ - 1) / (2 * exp x))) (a := 0)
      (fun x _ => ?_) (fun x hx => ?_) ?_ hz
    · refine ((F_slope κ x).sub ((dn_slope κ x).div ((hasDerivAt_exp x).const_mul 2) (by positivity))).congr_deriv ?_
      have := (exp_pos x).ne'; field_simp; ring
    · have := dn_pos κ x; have := exp_pos κ; have h1 : 1 < exp x := one_lt_exp_iff.mpr hx
      exact neg_lt_zero.mpr (div_pos (mul_pos ‹_› (by linarith)) (by positivity))
    · have q : Tendsto (fun z => dn κ z / (2 * exp z)) atTop (𝓝 0) := (dn_top κ).div_atTop (tendsto_exp_atTop.const_mul_atTop two_pos)
      simpa using (F_top κ).sub q
  rw [sub_pos, div_lt_iff₀ (by positivity)] at H
  linarith

lemma M_gt {z : ℝ} (hz : 0 < z) : Fz κ z / 2 < Mz κ z := by
  have := pos_of_falls (H := fun z => Mz κ z - Fz κ z / 2) (H' := fun x => -(exp x * Fz κ x) - -dn κ x / 2) (a := 0) (fun x _ => (M_slope κ x).sub ((F_slope κ x).div_const 2))
    (fun x hx => by have := dn_lt κ hx; linarith) (by simpa using (M_top κ).sub ((F_top κ).div_const 2)) hz
  linarith

lemma Q_lt (z : ℝ) : Qz κ z < Mz κ z / exp z := by
  have := pos_of_falls (H := fun z => Mz κ z / exp z - Qz κ z) (H' := fun x => -(Mz κ x / exp x)) (a := z - 1)
    (fun x _ => (((M_slope κ x).div (hasDerivAt_exp x) (exp_pos x).ne').sub (Q_slope κ x)).congr_deriv (by have := (exp_pos x).ne'; field_simp; ring))
    (fun x _ => neg_lt_zero.mpr (div_pos (M_pos κ x) (exp_pos x))) (by simpa using ((M_top κ).div_atTop tendsto_exp_atTop).sub (Q_top κ)) (show z - 1 < z by linarith)
  linarith

/-! ## The least over `s`, and its slope -/

/-- `ψ'(k)`. -/
noncomputable def dpsi : ℝ := deriv psi (exp κ)

/-- The least over `s` of the difference of the two sides of (ii), times the chance. -/
noncomputable def Nz (z : ℝ) : ℝ := dpsi κ * (Fz κ z + dn κ z / exp κ) - L2z κ z + Lz κ z ^ 2 / Fz κ z - dn κ z * (Qz κ z + Fz κ z / exp κ) ^ 2 / (Fz κ z * Mz κ z)

/-- `y = k s - 1` at the `s` of the least value. -/
noncomputable def yz (z : ℝ) : ℝ := (exp κ * Qz κ z + Fz κ z) / Mz κ z - 1

noncomputable def gz (z : ℝ) : ℝ := exp z * (exp κ * dpsi κ - 1 + yz κ z ^ 2)

lemma y_slope (z : ℝ) : HasDerivAt (yz κ) (exp z * Fz κ z * yz κ z / Mz κ z - 1) z := by
  have hM := (M_pos κ z).ne'
  refine (((((Q_slope κ z).const_mul (exp κ)).add (F_slope κ z)).div (M_slope κ z) hM).sub_const 1).congr_deriv ?_
  have e : dn κ z = Mz κ z - (exp κ - exp z) * Fz κ z := by unfold Mz; ring
  simp only [Pi.add_apply]
  unfold yz; rw [e]; field_simp; ring

lemma g_slope (z : ℝ) : HasDerivAt (gz κ) (gz κ z + 2 * (exp z * yz κ z) * (exp z * Fz κ z * yz κ z / Mz κ z - 1)) z :=
  ((hasDerivAt_exp z).mul (((y_slope κ z).pow 2).const_add (exp κ * dpsi κ - 1))).congr_deriv (by simp only [Pi.pow_apply]; unfold gz; push_cast; ring)

/-- The slope of the least value: only the end moves. -/
lemma N_slope (z : ℝ) : HasDerivAt (Nz κ) (dn κ z * (1 - gz κ z) / exp κ ^ 2) z := by
  have hM := (M_pos κ z).ne'
  have hF := (F_pos κ z).ne'
  have hk := (exp_pos κ).ne'
  have d1 := ((F_slope κ z).add ((dn_slope κ z).div_const (exp κ))).const_mul (dpsi κ)
  have d2 := ((L_slope κ z).pow 2).div (F_slope κ z) hF
  have d3 := ((dn_slope κ z).mul (((Q_slope κ z).add ((F_slope κ z).div_const (exp κ))).pow 2)).div ((F_slope κ z).mul (M_slope κ z)) (mul_ne_zero hF hM)
  refine (((d1.sub (L2_slope κ z)).add d2).sub d3).congr_deriv ?_
  have eL : Lz κ z = Qz κ z + z * Fz κ z := by unfold Qz; ring
  have e : dn κ z = Mz κ z - (exp κ - exp z) * Fz κ z := by unfold Mz; ring
  simp only [Pi.pow_apply, Pi.mul_apply, Pi.add_apply]
  unfold gz yz; rw [eL]
  generalize dpsi κ = D at *
  generalize Qz κ z = Q at *
  generalize Fz κ z = F at *
  generalize Mz κ z = M at *
  generalize dn κ z = G at *
  generalize exp κ = K at *
  generalize exp z = X at *
  subst e
  push_cast; field_simp; ring

/-- Where the slope is 0 it falls. -/
lemma g_rises (h : exp κ ≤ 2) {z : ℝ} (hz : gz κ z = 1) : 0 < gz κ z + 2 * (exp z * yz κ z) * (exp z * Fz κ z * yz κ z / Mz κ z - 1) := by
  rw [hz]
  have hM := M_pos κ z
  have hl := M_lt κ h z
  set Y := exp z * yz κ z with hY
  have r : 1 / 2 < Fz κ z / Mz κ z := by rw [lt_div_iff₀ hM]; linarith
  have e : 2 * Y * (exp z * Fz κ z * yz κ z / Mz κ z - 1) = 2 * Y ^ 2 * (Fz κ z / Mz κ z) - 2 * Y := by rw [hY]; ring
  rw [e]
  rcases eq_or_ne Y 0 with h0 | h0
  · rw [h0]; norm_num
  · have : 0 < Y ^ 2 := by positivity
    nlinarith [sq_nonneg (Y - 1)]

/-! ## Its limits -/

lemma total_time : (∫ τ, (fun τ => τ) τ * dn κ τ) = psi (exp κ) := by
  have w1 := whole_one κ κ
  have w0 := (whole_zero 1 1 κ κ).1
  unfold cutOn at w1 w0; rw [setIntegral_univ] at w1 w0
  have e : (fun τ => gOne 1 1 κ κ τ * exp (gOf κ κ τ)) = fun τ => exp κ * (τ * dn κ τ) - exp κ * psi (exp κ) * (1 * dn κ τ) := by funext τ; rw [g_time]; unfold dn; ring
  rw [e, integral_sub ((small_time κ).int.const_mul _) ((small_one κ).int.const_mul _), integral_const_mul, integral_const_mul] at w0
  have w1' : (∫ τ, 1 * dn κ τ) = 1 := w1
  rw [w1'] at w0
  have := (exp_pos κ).ne'
  have h : exp κ * ((∫ τ, τ * dn κ τ) - psi (exp κ)) = 0 := by linarith
  have := (mul_eq_zero.mp h).resolve_left this
  show (∫ τ, τ * dn κ τ) = _
  linarith

lemma total_square : (∫ τ, (fun τ => τ * τ) τ * dn κ τ) = dpsi κ + psi (exp κ) ^ 2 := by
  have w1 : (∫ τ, 1 * dn κ τ) = 1 := by have := whole_one κ κ; unfold cutOn at this; rwa [setIntegral_univ] at this
  have w0 := (whole_zero 1 1 κ κ).2.1
  have t : (∫ τ, τ * dn κ τ) = psi (exp κ) := total_time κ
  unfold cutOn at w0; rw [setIntegral_univ] at w0
  set K := exp κ with hK
  set c := psi K with hc
  have e : (fun τ => (gTwo 1 1 κ κ τ + gOne 1 1 κ κ τ * gOne 1 1 κ κ τ) * exp (gOf κ κ τ)) =
      fun τ => K ^ 2 * (τ * τ * dn κ τ) + ((K - 2 * K ^ 2 * c) * (τ * dn κ τ) + (K ^ 2 * c ^ 2 - K * c - K ^ 2 * dpsi κ) * (1 * dn κ τ)) := by
    funext τ
    have e2 : gTwo 1 1 κ κ τ = K * (τ - c) - K ^ 2 * dpsi κ := by
      have g := g_time κ τ
      rw [← hK, ← hc] at g; rw [← g]
      unfold gTwo gOne spread dpsi eOf; rw [← hK]; ring
    rw [e2, g_time]; unfold dn; rw [← hK, ← hc]; ring
  have i2 := (small_time κ).mul_int (small_time κ)
  have i3 : Integrable fun τ => (K - 2 * K ^ 2 * c) * (τ * dn κ τ) + (K ^ 2 * c ^ 2 - K * c - K ^ 2 * dpsi κ) * (1 * dn κ τ) :=
    ((small_time κ).int.const_mul _).add ((small_one κ).int.const_mul _)
  rw [e, integral_add (i2.const_mul _) i3, integral_add ((small_time κ).int.const_mul _) ((small_one κ).int.const_mul _),
    integral_const_mul, integral_const_mul, integral_const_mul, w1, t] at w0
  have hk : K ^ 2 ≠ 0 := by rw [hK]; positivity
  have h : K ^ 2 * ((∫ τ, τ * τ * dn κ τ) - (dpsi κ + c ^ 2)) = 0 := by linear_combination w0
  have := (mul_eq_zero.mp h).resolve_left hk
  show (∫ τ, τ * τ * dn κ τ) = _
  linarith

lemma F_bot : Tendsto (Fz κ) atBot (𝓝 1) := by
  have h := tail_bot (small_one κ).int
  have w1 : (∫ τ, 1 * dn κ τ) = 1 := by have := whole_one κ κ; unfold cutOn at this; rwa [setIntegral_univ] at this
  rwa [w1] at h

lemma M_bot : Tendsto (Mz κ) atBot (𝓝 (exp κ)) := by
  have := (((tendsto_exp_atBot.const_sub (exp κ))).mul (F_bot κ)).add (dn_bot κ)
  rw [sub_zero, mul_one, add_zero] at this; exact this

lemma N_bot : Tendsto (Nz κ) atBot (𝓝 0) := by
  have hk := (exp_pos κ).ne'
  have F := F_bot κ
  have L := tail_bot (small_time κ).int
  rw [total_time] at L
  have L2 := tail_bot ((small_time κ).mul_int (small_time κ))
  rw [total_square] at L2
  have G := dn_bot κ
  have G1 : Tendsto (fun z => z * dn κ z) atBot (𝓝 0) := by simpa using (small_time κ).vanish (small_one κ) (p_grows κ).2
  have G2 : Tendsto (fun z => z * z * dn κ z) atBot (𝓝 0) := (small_time κ).vanish (small_time κ) (p_grows κ).2
  have A : Tendsto (fun z => Lz κ z + Fz κ z / exp κ) atBot (𝓝 (psi (exp κ) + 1 / exp κ)) := L.add (F.div_const _)
  have T : Tendsto (fun z => dn κ z * (Qz κ z + Fz κ z / exp κ) ^ 2) atBot (𝓝 0) := by
    have := ((G.mul (A.pow 2)).sub ((G1.mul (A.mul F)).const_mul 2)).add (G2.mul (F.pow 2))
    simp only [zero_mul, mul_zero, sub_zero, add_zero] at this
    refine this.congr fun z => ?_
    unfold Qz; ring
  have := (((F.add (G.div_const (exp κ))).const_mul (dpsi κ)).sub L2).add ((L.pow 2).div F one_ne_zero) |>.sub (T.div (F.mul (M_bot κ)) (mul_ne_zero one_ne_zero hk))
  have e : dpsi κ * (1 + 0 / exp κ) - (dpsi κ + psi (exp κ) ^ 2) + psi (exp κ) ^ 2 / 1 - 0 / (1 * exp κ) = 0 := by simp
  rw [e] at this; exact this

/-- Far up it is not below what tends to 0. -/
lemma N_top_low {z : ℝ} (hz : 0 < z) (hψ : 0 ≤ dpsi κ) (h : exp κ ≤ 2) : -(L2z κ z + 2 * (2 + 1 / exp κ) ^ 2 * dn κ z) ≤ Nz κ z := by
  have hF := F_pos κ z; have hM := M_pos κ z; have hG := dn_pos κ z; have hK := exp_pos κ; have hQ := Q_pos κ z
  have q : Qz κ z ≤ 2 * Fz κ z := by
    have h1 := Q_lt κ z
    have h2 : Mz κ z / exp z ≤ Mz κ z := div_le_self hM.le (one_le_exp hz.le)
    linarith [M_lt κ h z]
  have a : (Qz κ z + Fz κ z / exp κ) ^ 2 ≤ (Fz κ z * (2 + 1 / exp κ)) ^ 2 := by
    apply pow_le_pow_left₀ (by positivity)
    have : Fz κ z * (2 + 1 / exp κ) = 2 * Fz κ z + Fz κ z / exp κ := by ring
    linarith
  have b : dn κ z * (Qz κ z + Fz κ z / exp κ) ^ 2 / (Fz κ z * Mz κ z) ≤ 2 * (2 + 1 / exp κ) ^ 2 * dn κ z := by
    rw [div_le_iff₀ (by positivity)]
    have m := M_gt κ hz
    calc dn κ z * (Qz κ z + Fz κ z / exp κ) ^ 2 ≤ dn κ z * (Fz κ z * (2 + 1 / exp κ)) ^ 2 := by gcongr
      _ = 2 * (2 + 1 / exp κ) ^ 2 * dn κ z * (Fz κ z * (Fz κ z / 2)) := by ring
      _ ≤ _ := by gcongr
  have c : 0 ≤ dpsi κ * (Fz κ z + dn κ z / exp κ) := by positivity
  have d : 0 ≤ Lz κ z ^ 2 / Fz κ z := by positivity
  unfold Nz; linarith

/-- **`J` is not below 0** for shapes up to 2. -/
theorem least_nonneg (h : exp κ ≤ 2) (hψ : 0 ≤ dpsi κ) (z : ℝ) : 0 ≤ Nz κ z := by
  by_contra hn
  rw [not_le] at hn
  have cont : Continuous (Nz κ) := continuous_iff_continuousAt.mpr fun z => (N_slope κ z).continuousAt
  -- both ends are higher
  obtain ⟨a, ha⟩ := (((N_bot κ).eventually (lt_mem_nhds hn)).and (eventually_lt_atBot z)).exists
  have low : Tendsto (fun z => -(L2z κ z + 2 * (2 + 1 / exp κ) ^ 2 * dn κ z)) atTop (𝓝 0) := by
    have := ((tail_top ((small_time κ).mul_int (small_time κ))).add ((dn_top κ).const_mul (2 * (2 + 1 / exp κ) ^ 2))).neg
    rw [mul_zero, add_zero, neg_zero] at this; exact this
  obtain ⟨b, hb⟩ := ((low.eventually (lt_mem_nhds hn)).and ((eventually_gt_atTop z).and (eventually_gt_atTop 0))).exists
  have hb1 : Nz κ z < Nz κ b := lt_of_lt_of_le hb.1 (N_top_low κ hb.2.2 hψ h)
  obtain ⟨c, hc, hmin⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr (ha.2.trans hb.2.1).le) cont.continuousOn
  have hz : z ∈ Icc a b := ⟨ha.2.le, hb.2.1.le⟩
  have hca : a ≠ c := fun e => absurd (hmin hz) (by rw [← e]; exact not_le.mpr ha.1)
  have hcb : c ≠ b := fun e => absurd (hmin hz) (by rw [e]; exact not_le.mpr hb1)
  have loc : IsLocalMin (Nz κ) c := hmin.isLocalMin (Icc_mem_nhds (lt_of_le_of_ne hc.1 hca) (lt_of_le_of_ne hc.2 hcb))
  have zero := loc.hasDerivAt_eq_zero (N_slope κ c)
  have g1 : gz κ c = 1 := by
    have := (dn_pos κ c).ne'; have := (exp_pos κ).ne'
    rw [div_eq_zero_iff, mul_eq_zero] at zero
    rcases zero with (h | h) | h
    · contradiction
    · linarith
    · exact absurd h (by positivity)
  have dN : deriv (Nz κ) = fun z => dn κ z * (1 - gz κ z) / exp κ ^ 2 := funext fun z => (N_slope κ z).deriv
  have two : HasDerivAt (deriv (Nz κ)) (-(dn κ c * (gz κ c + 2 * (exp c * yz κ c) * (exp c * Fz κ c * yz κ c / Mz κ c - 1)) / exp κ ^ 2)) c := by
    rw [dN]
    exact (((dn_slope κ c).mul ((g_slope κ c).const_sub 1)).div_const _).congr_deriv (by rw [g1]; ring)
  have neg : deriv (deriv (Nz κ)) c < 0 := by
    rw [two.deriv]
    have := g_rises κ h g1; have := dn_pos κ c
    exact neg_lt_zero.mpr (by positivity)
  have top : IsLocalMax (Nz κ) c := isLocalMax_of_deriv_deriv_neg neg loc.deriv_eq_zero cont.continuousAt
  have flat : Nz κ =ᶠ[𝓝 c] fun _ => Nz κ c := by filter_upwards [loc, top] with x h1 h2 using le_antisymm h2 h1
  have : deriv (deriv (Nz κ)) c = 0 := by
    rw [flat.deriv.deriv_eq]; simp
  linarith

/-! ## The statement for Lemma 8 -/

/-- `∫ τ e^τ`, above `z`. -/
lemma tail_time_age (z : ℝ) : tail κ (fun τ => τ * exp τ) z = exp κ * Lz κ z + Fz κ z + z * dn κ z := by
  refine tail_eq ((small_time κ).mul_int (small_age κ)) (H := fun z => exp κ * Lz κ z + Fz κ z + z * dn κ z) (fun τ => ?_) ?_ z
  · exact ((((L_slope κ τ).const_mul (exp κ)).add (F_slope κ τ)).add ((hasDerivAt_id τ).mul (dn_slope κ τ))).congr_deriv (by simp only [id]; ring)
  · have G1 : Tendsto (fun z => z * dn κ z) atTop (𝓝 0) := by simpa using (small_time κ).vanish (small_one κ) (p_grows κ).1
    have := (((tail_top (small_time κ).int).const_mul (exp κ)).add (F_top κ)).add G1
    simp only [mul_zero, add_zero] at this; exact this

/-- `∫ e^(2 τ)`, above `z`. -/
lemma tail_age_square (z : ℝ) : tail κ (fun τ => exp τ * exp τ) z = (exp κ + 1) * (exp κ * Fz κ z + dn κ z) + exp z * dn κ z := by
  refine tail_eq ((small_age κ).mul_int (small_age κ)) (H := fun z => (exp κ + 1) * (exp κ * Fz κ z + dn κ z) + exp z * dn κ z) (fun τ => ?_) ?_ z
  · exact ((((F_slope κ τ).const_mul (exp κ)).add (dn_slope κ τ)).const_mul (exp κ + 1) |>.add ((hasDerivAt_exp τ).mul (dn_slope κ τ))).congr_deriv (by ring)
  · have G1 : Tendsto (fun z => exp z * dn κ z) atTop (𝓝 0) := by simpa using (small_age κ).vanish (small_one κ) (p_grows κ).1
    have := ((((F_top κ).const_mul (exp κ)).add (dn_top κ)).const_mul (exp κ + 1)).add G1
    simp only [mul_zero, add_zero] at this; exact this

variable {κ} in
lemma lin_int {V W : ℝ → ℝ} (i : Integrable fun τ => V τ * dn κ τ) (j : Integrable fun τ => W τ * dn κ τ) (a b : ℝ) : Integrable fun τ => (a * V τ + b * W τ) * dn κ τ := by
  refine ((i.const_mul a).add (j.const_mul b)).congr (Eventually.of_forall fun τ => ?_)
  simp only [Pi.add_apply]; ring

variable {κ} in
lemma tail_lin {V W : ℝ → ℝ} (i : Integrable fun τ => V τ * dn κ τ) (j : Integrable fun τ => W τ * dn κ τ) (a b z : ℝ) :
    tail κ (fun τ => a * V τ + b * W τ) z = a * tail κ V z + b * tail κ W z := by
  unfold tail
  rw [← integral_const_mul, ← integral_const_mul, ← integral_add (i.const_mul a).integrableOn (j.const_mul b).integrableOn]
  exact setIntegral_congr_fun measurableSet_Ioi fun τ _ => by ring

/-- A mean above `q = e^z`, by the integrals here. -/
lemma mean_eq (f : ℝ → ℝ) (z : ℝ) : condMean (exp κ) (exp z) f = tail κ (fun τ => f (exp τ)) z / Fz κ z := by
  have h := condMean_eq (c := exp z) (exp_pos z) κ κ f
  simp only [sub_self, exp_zero, one_mul, log_exp] at h
  rw [h]; rfl

/-- **Theorem 19, part 1**: Lemma 8's conditions hold at every shape up to 2, in every direction. -/
theorem tilted_small {k : ℝ} (hk : 0 < k) (h2 : k ≤ 2) (s : ℝ) : Tilted k s := by
  obtain ⟨κ, rfl⟩ : ∃ κ, k = exp κ := ⟨log k, (exp_log hk).symm⟩
  have hk0 := hk.ne'
  have sp := (spread_bounds hk).1
  unfold spread at sp
  have big : 1 < exp κ * dpsi κ := by
    unfold dpsi
    have : exp κ * 1 < exp κ * (exp κ * deriv psi (exp κ)) := by linarith
    exact lt_of_mul_lt_mul_left this hk.le
  have hψ : 0 ≤ dpsi κ := by
    by_contra h; push Not at h
    linarith [mul_neg_of_pos_of_neg hk h]
  refine ⟨0, (2 * s - dpsi κ) / exp κ, fun x hx => ?_, fun q hq => ?_⟩
  · have e : tiltE (exp κ) s 0 ((2 * s - dpsi κ) / exp κ) x = x / exp κ ^ 2 * ((s * exp κ - 1) ^ 2 + (exp κ * dpsi κ - 1)) := by
      unfold tiltE dpsi; field_simp; ring
    rw [e]
    have : 0 < exp κ * dpsi κ - 1 := by linarith
    positivity
  · obtain ⟨z, rfl⟩ : ∃ z, q = exp z := ⟨log q, (exp_log hq).symm⟩
    have hF := F_pos κ z; have hM := M_pos κ z; have hG := dn_pos κ z
    have i1 := (small_one κ).int; have it := (small_time κ).int; have ia := (small_age κ).int
    have itt := (small_time κ).mul_int (small_time κ); have ita := (small_time κ).mul_int (small_age κ); have iaa := (small_age κ).mul_int (small_age κ)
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
    have m3 : condMean (exp κ) (exp z) (tiltE (exp κ) s 0 ((2 * s - dpsi κ) / exp κ)) = (dpsi κ * Fz κ z + (s ^ 2 - (2 * s - dpsi κ) / exp κ) * (exp κ * Fz κ z + dn κ z) - 2 * s * Fz κ z + (2 * s - dpsi κ) * Fz κ z) / Fz κ z := by
      rw [mean_eq, ← tail_age]
      congr 1
      have e : (fun τ => tiltE (exp κ) s 0 ((2 * s - dpsi κ) / exp κ) (exp τ)) = fun τ => (dpsi κ - 2 * s + (2 * s - dpsi κ)) * 1 + (s ^ 2 - (2 * s - dpsi κ) / exp κ) * exp τ := by
        funext τ; unfold tiltE dpsi; field_simp; ring
      rw [e, tail_lin i1 ia]
      unfold Fz; ring
    -- a square, and the least value
    have key : condMean (exp κ) (exp z) (tiltE (exp κ) s 0 ((2 * s - dpsi κ) / exp κ)) - condVar (exp κ) (exp z) (fun x => log x - s * x) =
        (Nz κ z + dn κ z * Mz κ z / Fz κ z * (s - (Qz κ z + Fz κ z / exp κ) / Mz κ z) ^ 2) / Fz κ z := by
      rw [m2, m3, m1]; unfold Nz
      have eL : Lz κ z = Qz κ z + z * Fz κ z := by unfold Qz; ring
      have e : dn κ z = Mz κ z - (exp κ - exp z) * Fz κ z := by unfold Mz; ring
      have hF := hF.ne'; have hM := hM.ne'
      rw [eL]
      clear * - e hF hM hk0
      generalize dpsi κ = D at *
      generalize Qz κ z = Q at *
      generalize L2z κ z = R at *
      generalize Fz κ z = F at *
      generalize Mz κ z = M at *
      generalize dn κ z = G at *
      generalize exp κ = K at *
      generalize exp z = X at *
      subst e
      field_simp; ring
    have := least_nonneg κ h2 hψ z
    have p : 0 ≤ (Nz κ z + dn κ z * Mz κ z / Fz κ z * (s - (Qz κ z + Fz κ z / exp κ) / Mz κ z) ^ 2) / Fz κ z := by positivity
    linarith

end Surpyval.GammaRunningSmall

#print axioms Surpyval.GammaRunningSmall.tilted_small
