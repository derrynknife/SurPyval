import SurpyvalProofs.GrowthRates

/-!
# `InflectionS`: the curves `y'' = β y`

`docs/proofs/growth.rst`, "Two shapes: InflectionS", Lemma 4. `cc β u` and `ss β u` are the page's `C` and `S`: `cosh (√β u)` and `sinh (√β u) / √β`, which at `β = 0` are 1 and `u`. `yy β σ u = C + σ S` is the solution with the value 1 and the slope `σ` at 0.

The page has the concavity of `log y` from Hadamard's theorem on entire functions. Here it is seen without complex numbers: `v = y' / y` solves `v' = β - v ^ 2`, and as squares are convex the mean of two such `v` grows no faster than the `v` of the mean of the two places.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthInflectionCurve

noncomputable def cc (β u : ℝ) : ℝ := cosh (√β * u)
noncomputable def ss (β u : ℝ) : ℝ := ∫ v in (0:ℝ)..u, cosh (√β * v)
noncomputable def yy (β σ u : ℝ) : ℝ := cc β u + σ * ss β u

lemma cc_zero (β : ℝ) : cc β 0 = 1 := by simp [cc]
lemma ss_zero (β : ℝ) : ss β 0 = 0 := by simp [ss]
lemma yy_zero (β σ : ℝ) : yy β σ 0 = 1 := by simp [yy, cc_zero, ss_zero]
lemma cc_flat (u : ℝ) : cc 0 u = 1 := by simp [cc]
lemma ss_flat (u : ℝ) : ss 0 u = u := by simp [ss]

lemma ss_slope (β u : ℝ) : HasDerivAt (ss β) (cc β u) u := by
  have c : Continuous fun v => cosh (√β * v) := by fun_prop
  exact intervalIntegral.integral_hasDerivAt_right (c.intervalIntegrable _ _) (c.stronglyMeasurableAtFilter _ _) c.continuousAt

lemma root_ss (β u : ℝ) : √β * ss β u = sinh (√β * u) := by
  have e := intervalIntegral.mul_integral_comp_mul_left (a := 0) (b := u) (f := cosh) (√β)
  unfold ss; rw [e, intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _ => hasDerivAt_sinh x) (continuous_cosh.intervalIntegrable _ _)]; simp

/-- `S` of the page. -/
lemma ss_eq {β : ℝ} (hβ : 0 < β) (u : ℝ) : ss β u = sinh (√β * u) / √β := by
  rw [← root_ss, mul_div_cancel_left₀ _ (sqrt_pos.2 hβ).ne']

lemma cc_slope {β : ℝ} (hβ : 0 ≤ β) (u : ℝ) : HasDerivAt (cc β) (β * ss β u) u := by
  have := (hasDerivAt_cosh (√β * u)).comp u ((hasDerivAt_id u).const_mul (√β))
  refine this.congr_deriv ?_
  rw [← root_ss]; nth_rw 4 [← mul_self_sqrt hβ]; ring

lemma yy_slope {β : ℝ} (hβ : 0 ≤ β) (σ u : ℝ) : HasDerivAt (yy β σ) (β * ss β u + σ * cc β u) u := (cc_slope hβ u).add ((ss_slope β u).const_mul σ)

lemma square {β : ℝ} (hβ : 0 ≤ β) (u : ℝ) : cc β u ^ 2 - β * ss β u ^ 2 = 1 := by
  have a := cosh_sq_sub_sinh_sq (√β * u)
  rw [← root_ss, mul_pow, sq_sqrt hβ] at a; exact a

lemma one_le_cc (β u : ℝ) : 1 ≤ cc β u := one_le_cosh _

lemma le_ss {u : ℝ} (β : ℝ) (hu : 0 ≤ u) : u ≤ ss β u := by
  have c : Continuous fun v => cosh (√β * v) := by fun_prop
  have := intervalIntegral.integral_mono_on hu (continuous_const.intervalIntegrable (μ := volume) (E := ℝ) (u := fun _ => 1) _ _) (c.intervalIntegrable _ _) fun v _ => one_le_cosh (√β * v)
  simpa [ss] using this

lemma ss_nonneg {u : ℝ} (β : ℝ) (hu : 0 ≤ u) : 0 ≤ ss β u := hu.trans (le_ss β hu)
lemma ss_pos {u : ℝ} (β : ℝ) (hu : 0 < u) : 0 < ss β u := hu.trans_le (le_ss β hu.le)

lemma one_le_yy {β σ u : ℝ} (hσ : 0 ≤ σ) (hu : 0 ≤ u) : 1 ≤ yy β σ u := by
  have := mul_nonneg hσ (ss_nonneg β hu); have := one_le_cc β u; unfold yy; linarith

lemma yy_pos {β σ u : ℝ} (hσ : 0 ≤ σ) (hu : 0 ≤ u) : 0 < yy β σ u := one_pos.trans_le (one_le_yy hσ hu)

/-! ## The sum rules and the integral -/

lemma cc_sub {β : ℝ} (hβ : 0 ≤ β) (t l : ℝ) : cc β (t - l) = cc β t * cc β l - β * (ss β t * ss β l) := by
  have e : β * (ss β t * ss β l) = (√β * ss β t) * (√β * ss β l) := by nth_rw 1 [← mul_self_sqrt hβ]; ring
  rw [e, root_ss, root_ss]; unfold cc; rw [mul_sub, cosh_sub]

lemma ss_sub {β : ℝ} (hβ : 0 ≤ β) (t l : ℝ) : ss β (t - l) = ss β t * cc β l - cc β t * ss β l := by
  rcases hβ.eq_or_lt with rfl | h
  · simp [ss_flat, cc_flat]
  · have r := (sqrt_pos.2 h).ne'
    refine mul_left_cancel₀ r ?_
    have e : √β * (ss β t * cc β l - cc β t * ss β l) = (√β * ss β t) * cc β l - cc β t * (√β * ss β l) := by ring
    rw [e, root_ss, root_ss, root_ss, mul_sub, sinh_sub]; rfl

lemma cc_add {β : ℝ} (hβ : 0 ≤ β) (s u : ℝ) : cc β (s + u) = cc β s * cc β u + β * (ss β s * ss β u) := by
  have e : β * (ss β s * ss β u) = (√β * ss β s) * (√β * ss β u) := by nth_rw 1 [← mul_self_sqrt hβ]; ring
  rw [e, root_ss, root_ss]; unfold cc; rw [mul_add, cosh_add]

lemma ss_add {β : ℝ} (hβ : 0 ≤ β) (s u : ℝ) : ss β (s + u) = ss β s * cc β u + cc β s * ss β u := by
  rcases hβ.eq_or_lt with rfl | h
  · simp [ss_flat, cc_flat]
  · have r := (sqrt_pos.2 h).ne'
    refine mul_left_cancel₀ r ?_
    have e : √β * (ss β s * cc β u + cc β s * ss β u) = (√β * ss β s) * cc β u + cc β s * (√β * ss β u) := by ring
    rw [e, root_ss, root_ss, root_ss, mul_add, sinh_add]; rfl

/-- `S(t - l) / y(t)` has the slope `y(l) / y(t) ^ 2`, for any combination of `C` and `S`. -/
lemma share_slope {β : ℝ} (hβ : 0 ≤ β) (p q l t : ℝ) (h : p * cc β t + q * ss β t ≠ 0) :
    HasDerivAt (fun t => ss β (t - l) / (p * cc β t + q * ss β t)) ((p * cc β l + q * ss β l) / (p * cc β t + q * ss β t) ^ 2) t := by
  have d1 : HasDerivAt (fun t => ss β (t - l)) (cc β (t - l)) t := by simpa using (ss_slope β (t - l)).comp_sub_const t l
  have d2 := ((cc_slope hβ t).const_mul p).add ((ss_slope β t).const_mul q)
  refine (d1.div d2 h).congr_deriv ?_
  simp only [Pi.add_apply]
  congr 1
  rw [cc_sub hβ, ss_sub hβ]
  have := square hβ t
  linear_combination (p * cc β l + q * ss β l) * this

lemma share_integral {β : ℝ} (hβ : 0 ≤ β) (p q : ℝ) {l r : ℝ} (hlr : l ≤ r) (h : ∀ t ∈ Icc l r, 0 < p * cc β t + q * ss β t) :
    ∫ t in l..r, 1 / (p * cc β t + q * ss β t) ^ 2 = ss β (r - l) / ((p * cc β l + q * ss β l) * (p * cc β r + q * ss β r)) := by
  have hl := (h l ⟨le_rfl, hlr⟩).ne'
  have c : ContinuousOn (fun t => 1 / (p * cc β t + q * ss β t) ^ 2) (uIcc l r) := by
    rw [uIcc_of_le hlr]
    refine ContinuousOn.div (g := fun t => (p * cc β t + q * ss β t) ^ 2) continuousOn_const (fun t _ => ?_) fun t ht => (pow_pos (h t ht) 2).ne'
    exact ((((cc_slope hβ t).const_mul p).add ((ss_slope β t).const_mul q)).continuousAt.pow 2).continuousWithinAt
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun t => ss β (t - l) / (p * cc β t + q * ss β t) / (p * cc β l + q * ss β l)) (fun t ht => ?_) c.intervalIntegrable]
  · rw [sub_self, ss_zero, zero_div, zero_div, sub_zero, div_div, mul_comm]
  · rw [uIcc_of_le hlr] at ht
    refine ((share_slope hβ p q l t (h t ht).ne').div_const _).congr_deriv ?_
    have := (h t ht).ne'
    field_simp

/-- **Lemma 4** of growth.rst, the integral. -/
theorem growth_curve_integral {β σ : ℝ} (hβ : 0 ≤ β) (hσ : 0 ≤ σ) {l r : ℝ} (hl : 0 ≤ l) (hlr : l ≤ r) :
    ∫ t in l..r, 1 / yy β σ t ^ 2 = ss β (r - l) / (yy β σ l * yy β σ r) := by
  have := share_integral hβ 1 σ hlr fun t ht => by simpa [yy] using yy_pos (β := β) hσ (hl.trans ht.1)
  simpa [yy] using this

/-! ## The log of the curve is concave -/

lemma log_slope {β σ t : ℝ} (hβ : 0 ≤ β) (hσ : 0 ≤ σ) (ht : 0 ≤ t) : HasDerivAt (fun t => log (yy β σ t)) ((β * ss β t + σ * cc β t) / yy β σ t) t :=
  (yy_slope hβ σ t).log (yy_pos hσ ht).ne'

/-- `v = y' / y` solves `v' = β - v ^ 2`. -/
lemma riccati {β σ t : ℝ} (hβ : 0 ≤ β) (hσ : 0 ≤ σ) (ht : 0 ≤ t) :
    HasDerivAt (fun t => (β * ss β t + σ * cc β t) / yy β σ t) (β - ((β * ss β t + σ * cc β t) / yy β σ t) ^ 2) t := by
  have hy := (yy_pos (β := β) hσ ht).ne'
  have d := ((ss_slope β t).const_mul β).add ((cc_slope hβ t).const_mul σ)
  refine (d.div (yy_slope hβ σ t) hy).congr_deriv ?_
  simp only [Pi.add_apply]
  have e : β * cc β t + σ * (β * ss β t) = β * yy β σ t := by unfold yy; ring
  rw [e]; field_simp

/-- The slope of `log y` in the time. -/
noncomputable def vv (β σ t : ℝ) : ℝ := (β * ss β t + σ * cc β t) / yy β σ t

/-- `y' / y` is concave in `β` and `σ` together. -/
lemma vv_concave {t : ℝ} (ht : 0 ≤ t) {β₁ σ₁ β₂ σ₂ p q : ℝ} (h1 : 0 ≤ β₁) (k1 : 0 ≤ σ₁) (h2 : 0 ≤ β₂) (k2 : 0 ≤ σ₂) (hp : 0 ≤ p) (hq : 0 ≤ q) (hpq : p + q = 1) :
    p * vv β₁ σ₁ t + q * vv β₂ σ₂ t ≤ vv (p * β₁ + q * β₂) (p * σ₁ + q * σ₂) t := by
  set β := p * β₁ + q * β₂ with eβ
  set σ := p * σ₁ + q * σ₂ with eσ
  have hβ : 0 ≤ β := by positivity
  have hσ : 0 ≤ σ := by positivity
  let E (t : ℝ) : ℝ := vv β σ t - (p * vv β₁ σ₁ t + q * vv β₂ σ₂ t)
  let H (t : ℝ) : ℝ := log (yy β σ t) + (p * log (yy β₁ σ₁ t) + q * log (yy β₂ σ₂ t))
  have dE : ∀ t, 0 ≤ t → HasDerivAt E ((β - vv β σ t ^ 2) - (p * (β₁ - vv β₁ σ₁ t ^ 2) + q * (β₂ - vv β₂ σ₂ t ^ 2))) t := fun t ht =>
    (riccati hβ hσ ht).sub (((riccati h1 k1 ht).const_mul p).add ((riccati h2 k2 ht).const_mul q))
  have dH : ∀ t, 0 ≤ t → HasDerivAt H (vv β σ t + (p * vv β₁ σ₁ t + q * vv β₂ σ₂ t)) t := fun t ht =>
    (log_slope hβ hσ ht).add (((log_slope h1 k1 ht).const_mul p).add ((log_slope h2 k2 ht).const_mul q))
  have dEH : ∀ t, 0 ≤ t → HasDerivAt (fun t => E t * exp (H t)) (((β - vv β σ t ^ 2) - (p * (β₁ - vv β₁ σ₁ t ^ 2) + q * (β₂ - vv β₂ σ₂ t ^ 2))) * exp (H t) + E t * (exp (H t) * (vv β σ t + (p * vv β₁ σ₁ t + q * vv β₂ σ₂ t)))) t :=
    fun t ht => (dE t ht).mul (dH t ht).exp
  have up : MonotoneOn (fun t => E t * exp (H t)) (Ici 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun t ht => (dEH t ht).continuousAt.continuousWithinAt) (fun t ht => (dEH t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => ?_
    rw [(dEH t (interior_subset ht)).deriv]
    have sq : 0 ≤ p * q * (vv β₁ σ₁ t - vv β₂ σ₂ t) ^ 2 := by positivity
    have eq : ((β - vv β σ t ^ 2) - (p * (β₁ - vv β₁ σ₁ t ^ 2) + q * (β₂ - vv β₂ σ₂ t ^ 2))) * exp (H t) + E t * (exp (H t) * (vv β σ t + (p * vv β₁ σ₁ t + q * vv β₂ σ₂ t))) = p * q * (vv β₁ σ₁ t - vv β₂ σ₂ t) ^ 2 * exp (H t) := by
      have eq1 : q = 1 - p := by linarith
      simp only [E, eβ, eq1]; ring
    rw [eq]; positivity
  have E0 : E 0 = 0 := by simp [E, vv, ss_zero, cc_zero, yy_zero, eσ]
  have := up (self_mem_Ici : (0:ℝ) ∈ Ici 0) (show t ∈ Ici 0 from ht) ht
  simp only [E0, zero_mul] at this
  exact sub_nonneg.1 (nonneg_of_mul_nonneg_left this (exp_pos _))

/-- **Lemma 4** of growth.rst: `log y` is concave in `β` and `σ` together. -/
theorem growth_curve_concave {u : ℝ} (hu : 0 ≤ u) : ConcaveOn ℝ (Ici (0:ℝ) ×ˢ Ici (0:ℝ)) fun z : ℝ × ℝ => log (yy z.1 z.2 u) := by
  refine ⟨(convex_Ici 0).prod (convex_Ici 0), ?_⟩
  rintro ⟨β₁, σ₁⟩ ⟨h1 : 0 ≤ β₁, k1 : 0 ≤ σ₁⟩ ⟨β₂, σ₂⟩ ⟨h2 : 0 ≤ β₂, k2 : 0 ≤ σ₂⟩ p q hp hq hpq
  simp only [smul_eq_mul, Prod.smul_mk, Prod.mk_add_mk]
  have hβ : 0 ≤ p * β₁ + q * β₂ := by positivity
  have hσ : 0 ≤ p * σ₁ + q * σ₂ := by positivity
  let F (t : ℝ) : ℝ := log (yy (p * β₁ + q * β₂) (p * σ₁ + q * σ₂) t) - (p * log (yy β₁ σ₁ t) + q * log (yy β₂ σ₂ t))
  have dF : ∀ t, 0 ≤ t → HasDerivAt F (vv (p * β₁ + q * β₂) (p * σ₁ + q * σ₂) t - (p * vv β₁ σ₁ t + q * vv β₂ σ₂ t)) t := fun t ht =>
    (log_slope hβ hσ ht).sub (((log_slope h1 k1 ht).const_mul p).add ((log_slope h2 k2 ht).const_mul q))
  have upF : MonotoneOn F (Ici 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun t ht => (dF t ht).continuousAt.continuousWithinAt) (fun t ht => (dF t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => ?_
    rw [(dF t (interior_subset ht)).deriv]; exact sub_nonneg.2 (vv_concave (interior_subset ht) h1 k1 h2 k2 hp hq hpq)
  have := upF (self_mem_Ici : (0:ℝ) ∈ Ici 0) (show u ∈ Ici 0 from hu) hu
  simp only [F, yy_zero, log_one, mul_zero, add_zero, sub_zero] at this
  linarith

/-- **Lemma 4** of growth.rst: `log S` is concave in `β`. -/
theorem growth_swing_concave {u : ℝ} (hu : 0 < u) : ConcaveOn ℝ (Ici (0:ℝ)) fun β => log (ss β u) := by
  refine ⟨convex_Ici 0, fun β₁ h1 β₂ h2 p q hp hq hpq => ?_⟩
  have lim : ∀ β, Tendsto (fun σ : ℝ => log (yy β σ u) - log σ) atTop (𝓝 (log (ss β u))) := fun β => by
    have t : Tendsto (fun σ : ℝ => log (cc β u / σ + ss β u)) atTop (𝓝 (log (ss β u))) := by
      have a : Tendsto (fun σ : ℝ => cc β u / σ + ss β u) atTop (𝓝 (0 + ss β u)) := (tendsto_const_nhds.div_atTop tendsto_id).add_const _
      rw [zero_add] at a
      exact a.log (ss_pos β hu).ne'
    refine t.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with σ hσ
    rw [← log_div (yy_pos hσ.le hu.le).ne' hσ.ne']
    congr 1; unfold yy; field_simp
  have key : ∀ᶠ σ : ℝ in atTop, p * (log (yy β₁ σ u) - log σ) + q * (log (yy β₂ σ u) - log σ) ≤ log (yy (p * β₁ + q * β₂) σ u) - log σ := by
    filter_upwards [eventually_ge_atTop 0] with σ hσ
    have := (growth_curve_concave hu.le).2 (show ((β₁, σ) : ℝ × ℝ) ∈ Ici (0:ℝ) ×ˢ Ici (0:ℝ) from ⟨h1, hσ⟩) (show ((β₂, σ) : ℝ × ℝ) ∈ Ici (0:ℝ) ×ˢ Ici (0:ℝ) from ⟨h2, hσ⟩) hp hq hpq
    simp only [smul_eq_mul, Prod.smul_mk, Prod.mk_add_mk] at this
    rw [show p * σ + q * σ = σ by rw [← add_mul, hpq, one_mul]] at this
    linear_combination this - log σ * hpq
  exact le_of_tendsto_of_tendsto (((lim β₁).const_mul p).add ((lim β₂).const_mul q)) (lim _) key

/-- The edge `ψ = -1` of the early chart, `σ = √β coth(√β s)`, is a concave curve; so a triangle with its corners before the edge is before it. -/
theorem growth_edge_concave {s : ℝ} (hs : 0 < s) : ConcaveOn ℝ (Ici (0:ℝ)) fun β => cc β s / ss β s := by
  refine ⟨convex_Ici 0, fun β₁ h1 β₂ h2 p q hp hq hpq => ?_⟩
  have lim : ∀ β, Tendsto (fun σ : ℝ => vv β σ s) atTop (𝓝 (cc β s / ss β s)) := fun β => by
    have t : Tendsto (fun σ : ℝ => (β * ss β s / σ + cc β s) / (cc β s / σ + ss β s)) atTop (𝓝 ((0 + cc β s) / (0 + ss β s))) :=
      ((tendsto_const_nhds.div_atTop tendsto_id).add_const _).div ((tendsto_const_nhds.div_atTop tendsto_id).add_const _) (by rw [zero_add]; exact (ss_pos β hs).ne')
    rw [zero_add, zero_add] at t
    refine t.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with σ hσ
    have := (yy_pos (β := β) hσ.le hs.le).ne'
    have e1 : β * ss β s / σ + cc β s = (β * ss β s + σ * cc β s) / σ := by field_simp
    have e2 : cc β s / σ + ss β s = yy β σ s / σ := by unfold yy; field_simp
    unfold vv; rw [e1, e2]; field_simp
  have key : ∀ᶠ σ : ℝ in atTop, p * vv β₁ σ s + q * vv β₂ σ s ≤ vv (p * β₁ + q * β₂) σ s := by
    filter_upwards [eventually_ge_atTop 0] with σ hσ
    have := vv_concave hs.le h1 hσ h2 hσ hp hq hpq
    rwa [show p * σ + q * σ = σ by rw [← add_mul, hpq, one_mul]] at this
  exact le_of_tendsto_of_tendsto (((lim β₁).const_mul p).add ((lim β₂).const_mul q)) (lim _) key

end Surpyval.GrowthInflectionCurve

#print axioms Surpyval.GrowthInflectionCurve.growth_curve_integral
#print axioms Surpyval.GrowthInflectionCurve.growth_curve_concave
#print axioms Surpyval.GrowthInflectionCurve.growth_swing_concave
#print axioms Surpyval.GrowthInflectionCurve.growth_edge_concave
