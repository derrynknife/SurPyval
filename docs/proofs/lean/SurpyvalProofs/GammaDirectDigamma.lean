import SurpyvalProofs.GammaDirectKernel

/-!
# The solved Gamma: `log k - ψ(k)` as an integral, and its slopes

`ψ` is the slope of `log Γ`. For `docs/proofs/gamma_direct.rst`: `f(k) = log k - ψ(k) = ∫ η(t) e^{-kt} dt`, `β(k) = k f(k)` and
`A(k) = k² ψ'(k) - k = -k² f'(k)`.

* `log_sub_psi`: the integral. Both sides fall by the same number from `k` to `k + 1` (`ψ(k + 1) = ψ(k) + 1 / k`, and Frullani's integral), and both go to 0.
* `gamma_spread_falls`, `gamma_spread_at_zero`, `gamma_spread_at_infinity`: Lemma 5 of `docs/proofs/gamma_beta_gompertz.rst`: `A` falls strictly from 1 to 1/2.
* `beta_bounds`: `1/2 < β < 1`.
* `hasDerivAt_spread`, `spread_slope_bounds`: `-1/√12 ≤ k A'(k) ≤ 0`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaDirectDigamma

open GammaDirectKernel

/-! ## Definitions -/

/-- `ψ`, the slope of `log Γ`. -/
noncomputable def psi (k : ℝ) : ℝ := deriv (fun x => log (Gamma x)) k

/-- `f(k) = log k - ψ(k)`. -/
noncomputable def gap (k : ℝ) : ℝ := log k - psi k

/-- `β(k) = k (log k - ψ(k))`. -/
noncomputable def beta (k : ℝ) : ℝ := k * (log k - psi k)

/-- `A(k) = k² ψ'(k) - k`. -/
noncomputable def spread (k : ℝ) : ℝ := k ^ 2 * deriv psi k - k

/-- `∫ g(t) tⁿ e^{-kt} dt` over the numbers above 0. -/
noncomputable def lap (g : ℝ → ℝ) (n : ℕ) (k : ℝ) : ℝ := ∫ t in Ioi 0, g t * (t ^ n * exp (-(k * t)))

/-! ## Integrals with `e^{-kt}` -/

lemma integrable_pow_exp (n : ℕ) {k : ℝ} (hk : 0 < k) : IntegrableOn (fun t => t ^ n * exp (-(k * t))) (Ioi 0) := by
  have h := integrableOn_rpow_mul_exp_neg_mul_rpow (p := 1) (s := n) (b := k) (by have : (0 : ℝ) ≤ n := n.cast_nonneg
                                                                                  linarith) one_pos hk
  refine h.congr_fun (fun t _ => ?_) measurableSet_Ioi
  simp

lemma integral_pow_exp (n : ℕ) {k : ℝ} (hk : 0 < k) : ∫ t in Ioi 0, t ^ n * exp (-(k * t)) = n.factorial / k ^ (n + 1) := by
  have h := integral_rpow_mul_exp_neg_mul_Ioi (a := (n : ℝ) + 1) (r := k) (by positivity) hk
  have e : (∫ t in Ioi 0, t ^ n * exp (-(k * t))) = ∫ t in Ioi 0, t ^ ((n : ℝ) + 1 - 1) * exp (-(k * t)) := by
    refine setIntegral_congr_fun measurableSet_Ioi fun t _ => ?_
    simp
  rw [e, h, Gamma_nat_eq_factorial]
  have : (1 / k) ^ ((n : ℝ) + 1) = (1 / k) ^ (n + 1) := by exact_mod_cast rpow_natCast (1 / k) (n + 1)
  rw [this, one_div, inv_pow]; field_simp

variable {g : ℝ → ℝ} {C : ℝ}

lemma integrable_lap (hg : Measurable g) (hC : ∀ t, 0 < t → |g t| ≤ C) (n : ℕ) {k : ℝ} (hk : 0 < k) :
    IntegrableOn (fun t => g t * (t ^ n * exp (-(k * t)))) (Ioi 0) := by
  refine ((integrable_pow_exp n hk).const_mul C).mono' (by fun_prop) ?_
  refine (ae_restrict_iff' measurableSet_Ioi).2 (Eventually.of_forall fun t ht => ?_)
  have ht : 0 < t := ht
  rw [norm_mul, norm_eq_abs, norm_of_nonneg (by positivity)]
  exact mul_le_mul_of_nonneg_right (hC t ht) (by positivity)

/-- The slope in `k` takes down one more `t`. -/
lemma hasDerivAt_lap (hg : Measurable g) (hC : ∀ t, 0 < t → |g t| ≤ C) (n : ℕ) {k : ℝ} (hk : 0 < k) :
    HasDerivAt (lap g n) (-lap g (n + 1) k) k := by
  have hC0 : 0 ≤ C := (abs_nonneg _).trans (hC 1 one_pos)
  have d := (hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume.restrict (Ioi 0)) (F := fun k t => g t * (t ^ n * exp (-(k * t))))
    (F' := fun k t => -(g t * (t ^ (n + 1) * exp (-(k * t))))) (x₀ := k) (s := Ioi (k / 2)) (bound := fun t => C * (t ^ (n + 1) * exp (-(k / 2 * t))))
    (Ioi_mem_nhds (by linarith)) (Eventually.of_forall fun x => by fun_prop) (integrable_lap hg hC n hk) (by fun_prop) ?_
    ((integrable_pow_exp (n + 1) (by linarith)).const_mul C) ?_).2
  · refine d.congr_deriv ?_
    rw [integral_neg]; rfl
  · refine (ae_restrict_iff' measurableSet_Ioi).2 (Eventually.of_forall fun t ht x hx => ?_)
    have ht : 0 < t := ht
    have hx : k / 2 < x := hx
    rw [norm_neg, norm_mul, norm_eq_abs, norm_of_nonneg (by positivity)]
    have : exp (-(x * t)) ≤ exp (-(k / 2 * t)) := exp_le_exp.2 (by nlinarith)
    exact mul_le_mul (hC t ht) (mul_le_mul_of_nonneg_left this (by positivity)) (by positivity) hC0
  · refine Eventually.of_forall fun t x _ => ?_
    have a : HasDerivAt (fun x : ℝ => -(x * t)) (-t) x := ((hasDerivAt_id x).mul_const t).neg.congr_deriv (by simp)
    refine ((a.exp.const_mul (t ^ n)).const_mul (g t)).congr_deriv ?_
    ring

/-- With `v = k t`. -/
lemma lap_eq_scaled (g : ℝ → ℝ) (n : ℕ) {k : ℝ} (hk : 0 < k) :
    k ^ (n + 1) * lap g n k = ∫ v in Ioi 0, g (v / k) * (v ^ n * exp (-v)) := by
  have h := integral_comp_mul_left_Ioi (fun v => g (v / k) * (v ^ n * exp (-v))) 0 hk
  rw [mul_zero, smul_eq_mul] at h
  have e : (∫ t in Ioi 0, g (k * t / k) * ((k * t) ^ n * exp (-(k * t)))) = k ^ n * lap g n k := by
    unfold lap; rw [← integral_const_mul]
    refine setIntegral_congr_fun measurableSet_Ioi fun t _ => ?_
    simp only [mul_div_cancel_left₀ t hk.ne']; ring
  rw [e] at h
  rw [pow_succ, mul_right_comm, h]; field_simp

/-- An integral of a function above 0 is above 0. -/
lemma integral_pos_of_pos {h : ℝ → ℝ} (hi : IntegrableOn h (Ioi 0)) (hp : ∀ t, 0 < t → 0 < h t) : 0 < ∫ t in Ioi 0, h t := by
  rw [setIntegral_pos_iff_support_of_nonneg_ae ((ae_restrict_iff' measurableSet_Ioi).2 (Eventually.of_forall fun t ht => (hp t (mem_Ioi.1 ht)).le)) hi]
  have : Function.support h ∩ Ioi 0 = Ioi 0 := inter_eq_right.2 fun t ht => (hp t (mem_Ioi.1 ht)).ne'
  rw [this]; simp

/-! ## `ψ` -/

lemma differentiableAt_logGamma {k : ℝ} (hk : 0 < k) : DifferentiableAt ℝ (fun x => log (Gamma x)) k :=
  (differentiableAt_Gamma fun m => by have : (0 : ℝ) ≤ m := m.cast_nonneg
                                      linarith).log (Gamma_pos_of_pos hk).ne'

lemma hasDerivAt_logGamma {k : ℝ} (hk : 0 < k) : HasDerivAt (fun x => log (Gamma x)) (psi k) k := (differentiableAt_logGamma hk).hasDerivAt

lemma logGamma_add_one {k : ℝ} (hk : 0 < k) : log (Gamma (k + 1)) = log k + log (Gamma k) := by
  rw [Gamma_add_one hk.ne', log_mul hk.ne' (Gamma_pos_of_pos hk).ne']

lemma psi_add_one {k : ℝ} (hk : 0 < k) : psi (k + 1) = psi k + 1 / k := by
  have a : HasDerivAt (fun x => log (Gamma (x + 1))) (psi (k + 1)) k := (hasDerivAt_logGamma (k := k + 1) (by linarith)).comp_add_const k 1
  have b : HasDerivAt (fun x => log x + log (Gamma x)) (k⁻¹ + psi k) k := (hasDerivAt_log hk.ne').add (hasDerivAt_logGamma hk)
  have c := b.congr_of_eventuallyEq (f₁ := fun x => log (Gamma (x + 1))) (by filter_upwards [lt_mem_nhds hk] with x hx using logGamma_add_one hx)
  rw [a.unique c]; ring

lemma psi_le_log {k : ℝ} (hk : 0 < k) : psi k ≤ log k := by
  have h := convexOn_log_Gamma.le_slope_of_hasDerivAt (x := k) (y := k + 1) hk (mem_Ioi.2 (by linarith)) (by linarith) (hasDerivAt_logGamma hk)
  rw [slope_def_field] at h
  simp only [Function.comp] at h
  rw [logGamma_add_one hk] at h
  simpa using h

lemma log_le_psi_add {k : ℝ} (hk : 0 < k) : log k ≤ psi k + 1 / k := by
  have h := convexOn_log_Gamma.slope_le_of_hasDerivAt (x := k) (y := k + 1) hk (mem_Ioi.2 (by linarith)) (by linarith) (hasDerivAt_logGamma (k := k + 1) (by linarith))
  rw [slope_def_field] at h
  simp only [Function.comp] at h
  rw [logGamma_add_one hk, psi_add_one hk] at h
  simpa using h

lemma abs_lap_eta_le {k : ℝ} (hk : 0 < k) : |lap eta 0 k| ≤ 1 / k := by
  have h := norm_integral_le_of_norm_le (integrable_pow_exp 0 hk) (f := fun t => eta t * (t ^ 0 * exp (-(k * t)))) (μ := volume.restrict (Ioi 0))
    ((ae_restrict_iff' measurableSet_Ioi).2 (Eventually.of_forall fun t ht => by
      have ht : 0 < t := ht
      rw [norm_mul, norm_eq_abs, norm_of_nonneg (by positivity)]
      exact mul_le_of_le_one_left (by positivity) (abs_eta_le ht)))
  rw [integral_pow_exp 0 hk] at h
  simpa [lap] using h

/-- Both sides fall by the same number from `k` to `k + 1`. -/
lemma lap_eta_step {k : ℝ} (hk : 0 < k) : lap eta 0 k - lap eta 0 (k + 1) = 1 / k - log ((k + 1) / k) := by
  have i0 := integrable_lap measurable_eta (fun t ht => abs_eta_le ht) 0 hk
  have i1 := integrable_lap measurable_eta (fun t ht => abs_eta_le ht) 0 (k := k + 1) (by linarith)
  have j := integrable_pow_exp 0 hk
  have e : ∀ t ∈ Ioi (0 : ℝ), t⁻¹ • (exp (-(k * t)) - exp (-((k + 1) * t))) =
      t ^ 0 * exp (-(k * t)) - (eta t * (t ^ 0 * exp (-(k * t))) - eta t * (t ^ 0 * exp (-((k + 1) * t)))) := by
    intro t ht
    have ht : 0 < t := ht
    have h1 := one_sub_exp_pos ht
    have h2 : exp (-((k + 1) * t)) = exp (-(k * t)) * exp (-t) := by rw [← exp_add]; congr 1; ring
    rw [smul_eq_mul, h2]; unfold eta; field_simp; ring
  have ii : IntegrableOn (fun t : ℝ => t⁻¹ • (exp (-(k * t)) - exp (-((k + 1) * t)))) (Ioi 0) :=
    IntegrableOn.congr_fun (j.sub (i0.sub i1)) (fun t ht => (e t ht).symm) measurableSet_Ioi
  have fr := Frullani.integral_Ioi_eq (f := fun x => exp (-x)) (a := k) (b := k + 1) (L := (1 : ℝ)) (R := 0)
    ((by fun_prop : Continuous fun x : ℝ => exp (-x)).locallyIntegrable.locallyIntegrableOn _) hk (by linarith)
    ((by simpa using (by fun_prop : Continuous fun x : ℝ => exp (-x)).tendsto 0 : Tendsto (fun x : ℝ => exp (-x)) (𝓝 0) (𝓝 1)).mono_left nhdsWithin_le_nhds)
    (tendsto_exp_neg_atTop_nhds_zero) ii
  have s1 := integral_sub j (i0.sub i1)
  have s2 := integral_sub i0 i1
  simp only [Pi.sub_apply] at s1
  rw [setIntegral_congr_fun measurableSet_Ioi e, s1, s2, integral_pow_exp 0 hk] at fr
  unfold lap
  simp at fr ⊢; linarith

/-- **`log k - ψ(k) = ∫ η(t) e^{-kt} dt`**. -/
lemma log_sub_psi {k : ℝ} (hk : 0 < k) : log k - psi k = lap eta 0 k := by
  let d : ℝ → ℝ := fun k => log k - psi k - lap eta 0 k
  have step : ∀ k, 0 < k → d (k + 1) = d k := by
    intro k hk
    have a := lap_eta_step hk
    have b := psi_add_one hk
    have c : log ((k + 1) / k) = log (k + 1) - log k := log_div (by linarith) hk.ne'
    show log (k + 1) - psi (k + 1) - lap eta 0 (k + 1) = log k - psi k - lap eta 0 k
    rw [b]; linarith
  have many : ∀ n : ℕ, d (k + n) = d k := by
    intro n
    induction n with
    | zero => simp
    | succ n ih => rw [← ih, ← step (k + n) (by positivity)]; congr 1; push_cast; ring
  have small : ∀ x, 0 < x → |d x| ≤ 2 / x := by
    intro x hx
    have a := psi_le_log hx
    have b := log_le_psi_add hx
    have c := abs_le.1 (abs_lap_eta_le hx)
    have e : 2 / x = 1 / x + 1 / x := by ring
    rw [abs_le, e]
    constructor <;> simp only [d] <;> linarith [c.1, c.2]
  have lim : Tendsto (fun n : ℕ => 2 / (k + n)) atTop (𝓝 0) :=
    (tendsto_const_nhds (x := (2 : ℝ))).div_atTop (tendsto_atTop_add_const_left _ _ tendsto_natCast_atTop_atTop)
  have z : |d k| ≤ 0 := ge_of_tendsto' lim fun n => by
    have := small (k + n) (by positivity)
    rwa [many n] at this
  have := abs_nonpos_iff.1 z
  simp only [d] at this; linarith

/-! ## `β` and `A` -/

lemma hasDerivAt_psi {k : ℝ} (hk : 0 < k) : HasDerivAt psi (1 / k + lap eta 1 k) k := by
  have d := (hasDerivAt_log hk.ne').sub (hasDerivAt_lap measurable_eta (fun t ht => abs_eta_le ht) 0 hk)
  have e : psi =ᶠ[𝓝 k] log - lap eta 0 := by
    filter_upwards [lt_mem_nhds hk] with x hx
    have := log_sub_psi hx
    simp only [Pi.sub_apply]; linarith
  exact (d.congr_of_eventuallyEq e).congr_deriv (by simp)

/-- `β(k) = ∫ e⁻ᵛ η(v / k) dv`. -/
lemma beta_eq {k : ℝ} (hk : 0 < k) : beta k = ∫ v in Ioi 0, eta (v / k) * (v ^ 0 * exp (-v)) := by
  rw [← lap_eq_scaled eta 0 hk, ← log_sub_psi hk, beta]; ring

/-- `A(k) = ∫ e⁻ᵛ v η(v / k) dv`. -/
lemma spread_eq {k : ℝ} (hk : 0 < k) : spread k = ∫ v in Ioi 0, eta (v / k) * (v ^ 1 * exp (-v)) := by
  rw [← lap_eq_scaled eta 1 hk, spread, (hasDerivAt_psi hk).deriv]; field_simp; ring

/-- The slope of `f` is `-A / k²`. -/
lemma hasDerivAt_gap {k : ℝ} (hk : 0 < k) : HasDerivAt gap (-spread k / k ^ 2) k := by
  refine ((hasDerivAt_log hk.ne').sub (hasDerivAt_psi hk)).congr_deriv ?_
  rw [spread, (hasDerivAt_psi hk).deriv]; field_simp; ring

lemma integrable_pow_exp_one (n : ℕ) : IntegrableOn (fun v : ℝ => v ^ n * exp (-v)) (Ioi 0) := by simpa using integrable_pow_exp n one_pos

lemma integral_pow_exp_one (n : ℕ) : ∫ v in Ioi 0, v ^ n * exp (-v) = (n.factorial : ℝ) := by simpa using integral_pow_exp n one_pos

lemma integrable_eta_scaled (n : ℕ) {k : ℝ} (hk : 0 < k) : IntegrableOn (fun v => eta (v / k) * (v ^ n * exp (-v))) (Ioi 0) := by
  simpa using integrable_lap (g := fun v => eta (v / k)) (measurable_eta.comp (measurable_id.div_const k)) (fun t ht => abs_eta_le (div_pos ht hk)) n one_pos

/-- A mean of `η` is between its bounds. -/
lemma eta_mean_bounds {n : ℕ} (hn : (n.factorial : ℝ) = 1) {k : ℝ} (hk : 0 < k) :
    1 / 2 < (∫ v in Ioi 0, eta (v / k) * (v ^ n * exp (-v))) ∧ (∫ v in Ioi 0, eta (v / k) * (v ^ n * exp (-v))) < 1 := by
  have i := integrable_eta_scaled n hk
  have j := integrable_pow_exp_one n
  have v := integral_pow_exp_one n
  rw [hn] at v
  constructor
  · have p := integral_pos_of_pos (i.sub (j.const_mul (1 / 2))) fun t ht => by
      have := half_lt_eta (div_pos ht hk)
      have q : 0 < t ^ n * exp (-t) := by positivity
      simp only [Pi.sub_apply]; nlinarith
    have s := integral_sub i (j.const_mul (1 / 2))
    simp only [Pi.sub_apply] at s p
    rw [s, integral_const_mul, v] at p; linarith
  · have p := integral_pos_of_pos (j.sub i) fun t ht => by
      have := eta_lt_one (div_pos ht hk)
      have q : 0 < t ^ n * exp (-t) := by positivity
      simp only [Pi.sub_apply]; nlinarith
    have s := integral_sub j i
    simp only [Pi.sub_apply] at s p
    rw [s, v] at p; linarith

/-- `1/2 < β < 1`. -/
theorem beta_bounds {k : ℝ} (hk : 0 < k) : 1 / 2 < beta k ∧ beta k < 1 := by
  rw [beta_eq hk]; exact eta_mean_bounds (by simp) hk

theorem spread_bounds {k : ℝ} (hk : 0 < k) : 1 / 2 < spread k ∧ spread k < 1 := by
  rw [spread_eq hk]; exact eta_mean_bounds (by simp) hk

/-- **Lemma 5** of gamma_beta_gompertz.rst, first part. `k² ψ'(k) - k` falls strictly. -/
theorem gamma_spread_falls : StrictAntiOn spread (Ioi 0) := by
  intro a ha b hb hab
  have ha : 0 < a := ha
  have hb : 0 < b := hb
  rw [spread_eq ha, spread_eq hb]
  have i := integrable_eta_scaled 1 ha
  have j := integrable_eta_scaled 1 hb
  have p := integral_pos_of_pos (i.sub j) fun t ht => by
    have : eta (t / b) < eta (t / a) := strictMonoOn_eta (div_pos ht hb) (div_pos ht ha) (div_lt_div_of_pos_left ht ha hab)
    have q : 0 < t ^ 1 * exp (-t) := by positivity
    simp only [Pi.sub_apply]; nlinarith
  have s := integral_sub i j
  simp only [Pi.sub_apply] at s p
  rw [s] at p; linarith

lemma one_sub_le_spread {k : ℝ} (hk : 0 < k) : 1 - k ≤ spread k := by
  rw [spread_eq hk]
  have j1 := integrable_pow_exp_one 1
  have j0 := (integrable_pow_exp_one 0).const_mul k
  have s := integral_sub j1 j0
  have m := setIntegral_mono_on (j1.sub j0) (integrable_eta_scaled 1 hk) measurableSet_Ioi fun t ht => by
    have ht : 0 < t := ht
    have a := one_sub_inv_le_eta (div_pos ht hk)
    have q : 0 < t * exp (-t) := by positivity
    have e : (1 - 1 / (t / k)) * (t * exp (-t)) = t * exp (-t) - k * exp (-t) := by field_simp
    have := mul_le_mul_of_nonneg_right a q.le
    simp only [Pi.sub_apply, pow_one, pow_zero, one_mul]; linarith
  simp only [Pi.sub_apply] at s m
  rw [s, integral_const_mul, integral_pow_exp_one, integral_pow_exp_one] at m
  simpa using m

lemma spread_le_half_add {k : ℝ} (hk : 0 < k) : spread k ≤ 1 / 2 + 1 / (6 * k) := by
  rw [spread_eq hk]
  have j1 := (integrable_pow_exp_one 1).const_mul (1 / 2)
  have j2 := (integrable_pow_exp_one 2).const_mul (1 / (12 * k))
  have s := integral_add j1 j2
  have m := setIntegral_mono_on (integrable_eta_scaled 1 hk) (j1.add j2) measurableSet_Ioi fun t ht => by
    have ht : 0 < t := ht
    have a := eta_le_half_add (div_pos ht hk)
    have q : 0 < t * exp (-t) := by positivity
    have e : (1 / 2 + t / k / 12) * (t * exp (-t)) = 1 / 2 * (t * exp (-t)) + 1 / (12 * k) * (t ^ 2 * exp (-t)) := by field_simp
    have := mul_le_mul_of_nonneg_right a q.le
    simp only [Pi.add_apply, pow_one]; linarith
  simp only [Pi.add_apply] at s m
  rw [s, integral_const_mul, integral_const_mul, integral_pow_exp_one, integral_pow_exp_one] at m
  refine m.trans (le_of_eq ?_)
  simp; field_simp; norm_num

/-- **Lemma 5** of gamma_beta_gompertz.rst, second part. It goes to 1 as the shape goes to 0. -/
theorem gamma_spread_at_zero : Tendsto spread (𝓝[>] 0) (𝓝 1) := by
  have a : Tendsto (fun k : ℝ => 1 - k) (𝓝[>] 0) (𝓝 1) := by
    have := (by fun_prop : Continuous fun k : ℝ => 1 - k).tendsto 0
    rw [sub_zero] at this
    exact this.mono_left nhdsWithin_le_nhds
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' a tendsto_const_nhds ?_ ?_
  · filter_upwards [self_mem_nhdsWithin] with k hk using one_sub_le_spread hk
  · filter_upwards [self_mem_nhdsWithin] with k hk using (spread_bounds hk).2.le

/-- **Lemma 5** of gamma_beta_gompertz.rst, third part. It goes to 1/2 as the shape grows without end. -/
theorem gamma_spread_at_infinity : Tendsto spread atTop (𝓝 (1 / 2)) := by
  have a : Tendsto (fun k : ℝ => 1 / 2 + 1 / (6 * k)) atTop (𝓝 (1 / 2)) := by
    simpa using (tendsto_const_nhds (x := (1 / 2 : ℝ))).add ((tendsto_const_nhds (x := (1 : ℝ))).div_atTop (tendsto_id.const_mul_atTop (by norm_num : (0 : ℝ) < 6)))
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds a ?_ ?_
  · filter_upwards [Ioi_mem_atTop 0] with k hk using (spread_bounds hk).1.le
  · filter_upwards [Ioi_mem_atTop 0] with k hk using spread_le_half_add hk

/-- `A'(k)`. -/
noncomputable def spreadSlope (k : ℝ) : ℝ := -(1 / k) * ∫ v in Ioi 0, v / k * etaSlope (v / k) * (v ^ 1 * exp (-v))

lemma etaSlope_nonneg_le {t : ℝ} (ht : 0 < t) : |t * etaSlope t| ≤ 1 / √12 := by
  rw [abs_of_pos (mul_pos ht (etaSlope_pos ht))]; exact mul_etaSlope_le ht

lemma integrable_slope {k : ℝ} (hk : 0 < k) : IntegrableOn (fun v => v / k * etaSlope (v / k) * (v ^ 1 * exp (-v))) (Ioi 0) := by
  simpa using integrable_lap (g := fun v => v / k * etaSlope (v / k)) ((measurable_id.div_const k).mul (measurable_etaSlope.comp (measurable_id.div_const k)))
    (fun t ht => etaSlope_nonneg_le (div_pos ht hk)) 1 one_pos

/-- `A` has the slope `A'`. -/
theorem hasDerivAt_spread {k : ℝ} (hk : 0 < k) : HasDerivAt spread (spreadSlope k) k := by
  have me : ∀ x : ℝ, Measurable fun v => eta (v / x) := fun x => measurable_eta.comp (measurable_id.div_const x)
  have ms : ∀ x : ℝ, Measurable fun v => etaSlope (v / x) := fun x => measurable_etaSlope.comp (measurable_id.div_const x)
  have d := (hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume.restrict (Ioi 0)) (F := fun k v => eta (v / k) * (v ^ 1 * exp (-v)))
    (F' := fun k v => -(1 / k) * (v / k * etaSlope (v / k) * (v ^ 1 * exp (-v)))) (x₀ := k) (s := Ioi (k / 2)) (bound := fun v => 2 / k * (1 / √12 * (v ^ 1 * exp (-v))))
    (Ioi_mem_nhds (by linarith)) (Eventually.of_forall fun x => ((me x).mul (by fun_prop)).aestronglyMeasurable) (integrable_eta_scaled 1 hk)
    ((((measurable_id.div_const k).mul (ms k)).mul (by fun_prop)).const_mul _).aestronglyMeasurable ?_
    (((integrable_pow_exp_one 1).const_mul _).const_mul _) ?_).2
  · have e : spread =ᶠ[𝓝 k] fun k => ∫ v in Ioi 0, eta (v / k) * (v ^ 1 * exp (-v)) := by
      filter_upwards [lt_mem_nhds hk] with x hx using spread_eq hx
    refine (d.congr_of_eventuallyEq e).congr_deriv ?_
    rw [integral_const_mul]; rfl
  · refine (ae_restrict_iff' measurableSet_Ioi).2 (Eventually.of_forall fun t ht x hx => ?_)
    have ht : 0 < t := ht
    have hx : k / 2 < x := hx
    have hx0 : 0 < x := by linarith
    rw [norm_mul, norm_mul, norm_eq_abs, norm_eq_abs, abs_neg, abs_of_pos (by positivity : 0 < 1 / x), norm_of_nonneg (by positivity : 0 ≤ t ^ 1 * exp (-t))]
    have a : 1 / x ≤ 2 / k := by rw [div_le_div_iff₀ hx0 hk]; linarith
    exact mul_le_mul a (mul_le_mul_of_nonneg_right (etaSlope_nonneg_le (div_pos ht hx0)) (by positivity)) (by positivity) (by positivity)
  · refine (ae_restrict_iff' measurableSet_Ioi).2 (Eventually.of_forall fun t ht x hx => ?_)
    have ht : 0 < t := ht
    have hx : k / 2 < x := hx
    have hx0 : 0 < x := by linarith
    have a : HasDerivAt (fun x : ℝ => t / x) (-t / x ^ 2) x := by
      simpa [div_eq_mul_inv, neg_mul] using (hasDerivAt_inv hx0.ne').const_mul t
    refine (((hasDerivAt_eta (div_pos ht hx0)).comp x a).mul_const (t ^ 1 * exp (-t))).congr_deriv ?_
    ring

/-- **Lemma 1** of gamma_direct.rst, its last bound: `-1/√12 ≤ k A'(k) ≤ 0`. -/
theorem spread_slope_bounds {k : ℝ} (hk : 0 < k) : -(1 / √12) ≤ k * spreadSlope k ∧ k * spreadSlope k ≤ 0 := by
  have i := integrable_slope hk
  have j := (integrable_pow_exp_one 1).const_mul (1 / √12)
  have e : k * spreadSlope k = -∫ v in Ioi 0, v / k * etaSlope (v / k) * (v ^ 1 * exp (-v)) := by unfold spreadSlope; field_simp
  have up := setIntegral_mono_on i j measurableSet_Ioi fun t ht => by
    have ht : 0 < t := ht
    exact mul_le_mul_of_nonneg_right (mul_etaSlope_le (div_pos ht hk)) (by positivity)
  rw [integral_const_mul, integral_pow_exp_one] at up
  have lo : 0 ≤ ∫ v in Ioi 0, v / k * etaSlope (v / k) * (v ^ 1 * exp (-v)) := setIntegral_nonneg measurableSet_Ioi fun t ht => by
    have ht : 0 < t := ht
    have := etaSlope_pos (div_pos ht hk)
    positivity
  rw [e]
  constructor
  · simp at up ⊢; linarith
  · linarith

end Surpyval.GammaDirectDigamma

#print axioms Surpyval.GammaDirectDigamma.log_sub_psi
#print axioms Surpyval.GammaDirectDigamma.beta_bounds
#print axioms Surpyval.GammaDirectDigamma.gamma_spread_falls
#print axioms Surpyval.GammaDirectDigamma.gamma_spread_at_zero
#print axioms Surpyval.GammaDirectDigamma.gamma_spread_at_infinity
#print axioms Surpyval.GammaDirectDigamma.hasDerivAt_spread
#print axioms Surpyval.GammaDirectDigamma.spread_slope_bounds
