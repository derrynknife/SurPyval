import Mathlib

/-!
# The part of a gamma likelihood that its shape alone gives

Lemma 3 of `degradation_joint.rst`: `rho v = log (Gamma k) - k * log k + k` at `k = exp v` has the slope
`k * (psi k - log k)`, which rises from -1 to -1/2. The page takes Binet's integral; here `log k - psi k` is squeezed
between rational functions whose steps from `k` to `k + 1` are known.
-/

open Filter Topology Set Real

namespace Surpyval.DegradationGammaShape

/-- `log (Gamma x)`. -/
noncomputable def logG (x : ℝ) : ℝ := log (Gamma x)

/-- The digamma function: the slope of `log (Gamma x)`. -/
noncomputable def psi (x : ℝ) : ℝ := deriv logG x

/-- `log k - psi k`. -/
noncomputable def gap (x : ℝ) : ℝ := log x - psi x

lemma logG_contDiff {x : ℝ} (hx : 0 < x) : ContDiffAt ℝ 2 logG x := by
  have h1 : ContDiffAt ℂ 2 Complex.Gamma (x : ℂ) := by
    have ho : IsOpen {s : ℂ | 0 < s.re} := isOpen_lt continuous_const Complex.continuous_re
    have hd : DifferentiableOn ℂ Complex.Gamma {s : ℂ | 0 < s.re} := fun s hs =>
      (Complex.hasDerivAt_Gamma_of_re_pos hs).differentiableAt.differentiableWithinAt
    exact (hd.contDiffOn ho).contDiffAt (ho.mem_nhds (by simpa using hx))
  have h2 : ContDiffAt ℝ 2 Gamma x := h1.real_of_complex
  exact h2.log (Gamma_pos_of_pos hx).ne'

lemma hasDerivAt_logG {x : ℝ} (hx : 0 < x) : HasDerivAt logG (psi x) x :=
  ((logG_contDiff hx).differentiableAt (by norm_num)).hasDerivAt

lemma psi_differentiable {x : ℝ} (hx : 0 < x) : DifferentiableAt ℝ psi x :=
  ((logG_contDiff hx).derivWithin (m := 1) (by norm_num)).differentiableAt (by norm_num)

lemma logG_step {x : ℝ} (hx : 0 < x) : logG (x + 1) = logG x + log x := by
  unfold logG
  rw [Gamma_add_one hx.ne', log_mul hx.ne' (Gamma_pos_of_pos hx).ne', add_comm]

lemma psi_step {x : ℝ} (hx : 0 < x) : psi (x + 1) = psi x + 1 / x := by
  have h1 : HasDerivAt (fun y => logG (y + 1)) (psi (x + 1)) x := by
    simpa using (hasDerivAt_logG (by linarith : 0 < x + 1)).comp_add_const x 1
  have h2 : HasDerivAt (fun y => logG y + log y) (psi x + 1 / x) x := by
    simpa using (hasDerivAt_logG hx).fun_add (hasDerivAt_log hx.ne')
  have h3 : (fun y => logG (y + 1)) =ᶠ[𝓝 x] fun y => logG y + log y := by
    filter_upwards [lt_mem_nhds hx] with y hy using logG_step hy
  exact h1.unique (h2.congr_of_eventuallyEq h3)

lemma psi_slope_step {x : ℝ} (hx : 0 < x) : deriv psi (x + 1) = deriv psi x - 1 / x ^ 2 := by
  have h1 : HasDerivAt (fun y => psi (y + 1)) (deriv psi (x + 1)) x := by
    simpa using ((psi_differentiable (by linarith : 0 < x + 1)).hasDerivAt).comp_add_const x 1
  have h2 : HasDerivAt (fun y => psi y + y⁻¹) (deriv psi x - 1 / x ^ 2) x := by
    have := (psi_differentiable hx).hasDerivAt.fun_add (hasDerivAt_inv hx.ne')
    convert this using 1
    ring
  have h3 : (fun y => psi (y + 1)) =ᶠ[𝓝 x] fun y => psi y + y⁻¹ := by
    filter_upwards [lt_mem_nhds hx] with y hy
    rw [psi_step hy, one_div]
  exact h1.unique (h2.congr_of_eventuallyEq h3)

lemma logG_convex : ConvexOn ℝ (Ioi 0) logG := convexOn_log_Gamma

lemma psi_mono : MonotoneOn psi (Ioi 0) := by
  have := logG_convex.monotoneOn_derivWithin (fun x hx => (hasDerivAt_logG hx).differentiableAt.differentiableWithinAt)
  intro x hx y hy hxy
  have h := this hx hy hxy
  rwa [derivWithin_of_isOpen isOpen_Ioi hx, derivWithin_of_isOpen isOpen_Ioi hy] at h

lemma psi_slope_nonneg {x : ℝ} (hx : 0 < x) : 0 ≤ deriv psi x := by
  have := psi_mono.derivWithin_nonneg (x := x)
  rwa [derivWithin_of_isOpen isOpen_Ioi (mem_Ioi.2 hx)] at this

lemma psi_le_log {x : ℝ} (hx : 0 < x) : psi x ≤ log x := by
  have h := logG_convex.le_slope_of_hasDerivAt (x := x) (y := x + 1) hx (by simp; linarith) (by linarith)
    (hasDerivAt_logG hx)
  rw [slope_def_field, logG_step hx] at h
  simpa using h

lemma log_le_psi {x : ℝ} (hx : 0 < x) : log x ≤ psi (x + 1) := by
  have h := logG_convex.slope_le_of_hasDerivAt (x := x) (y := x + 1) hx (by simp; linarith) (by linarith)
    (hasDerivAt_logG (by linarith))
  rw [slope_def_field, logG_step hx] at h
  simpa using h

lemma gap_nonneg {x : ℝ} (hx : 0 < x) : 0 ≤ gap x := sub_nonneg.2 (psi_le_log hx)

lemma gap_le {x : ℝ} (hx : 0 < x) : gap x ≤ 1 / x := by
  have := log_le_psi hx
  rw [psi_step hx] at this
  unfold gap; linarith

lemma gap_step {x : ℝ} (hx : 0 < x) : gap x - gap (x + 1) = 1 / x - (log (x + 1) - log x) := by
  unfold gap; rw [psi_step hx]; ring

/-- A function that falls from each `x` to `x + 1` and is not below 0 far out is above 0. -/
lemma pos_of_steps {h : ℝ → ℝ} (hs : ∀ x, 0 < x → h (x + 1) < h x) {b : ℝ → ℝ} (hb : Tendsto b atTop (𝓝 0))
    (hl : ∀ x, 0 < x → b x ≤ h x) {x : ℝ} (hx : 0 < x) : 0 < h x := by
  have hn : ∀ y, 0 < y → 0 ≤ h y := by
    intro y hy
    have hk : ∀ n : ℕ, h (y + n) ≤ h y := by
      intro n
      induction n with
      | zero => simp
      | succ n ih =>
        have := hs (y + n) (by positivity)
        push_cast
        rw [← add_assoc]
        linarith
    refine le_of_tendsto (hb.comp (tendsto_atTop_add_const_left _ y tendsto_natCast_atTop_atTop)) ?_
    exact Eventually.of_forall fun n => (hl _ (by positivity)).trans (hk n)
  exact (hn _ (by linarith)).trans_lt (hs x hx)

/-- A function that falls everywhere and tends to 0 is above 0. -/
lemma pos_of_falls {g g' : ℝ → ℝ} (hd : ∀ x, 0 < x → HasDerivAt g (g' x) x) (hg : ∀ x, 0 < x → g' x < 0)
    (hl : Tendsto g atTop (𝓝 0)) {x : ℝ} (hx : 0 < x) : 0 < g x := by
  have ha : StrictAntiOn g (Ioi 0) := by
    refine strictAntiOn_of_deriv_neg (convex_Ioi 0) (fun y hy => (hd y hy).continuousAt.continuousWithinAt) ?_
    intro y hy
    rw [interior_Ioi] at hy
    rw [(hd y hy).deriv]
    exact hg y hy
  have h1 : 0 ≤ g (x + 1) := by
    refine le_of_tendsto hl ?_
    filter_upwards [eventually_ge_atTop (x + 1)] with y hy
    exact ha.antitoneOn (mem_Ioi.2 (by linarith)) (mem_Ioi.2 (by linarith)) hy
  exact h1.trans_lt (ha (mem_Ioi.2 hx) (mem_Ioi.2 (by linarith)) (by linarith))

lemma log_step_slope {x : ℝ} (hx : 0 < x) :
    HasDerivAt (fun y => log (y + 1) - log y) (1 / (x + 1) - 1 / x) x := by
  have h1 : HasDerivAt (fun y : ℝ => log (y + 1)) (1 / (x + 1)) x := by
    simpa using (hasDerivAt_log (by linarith : x + 1 ≠ 0)).comp_add_const x 1
  simpa using h1.fun_sub (hasDerivAt_log hx.ne')

/-- `log (1 + 1 / x)` is below the mean of `1 / x` and `1 / (x + 1)`. -/
lemma log_step_lt {x : ℝ} (hx : 0 < x) : log (x + 1) - log x < 1 / (2 * x) + 1 / (2 * (x + 1)) := by
  have := pos_of_falls (g := fun y => 1 / (2 * y) + 1 / (2 * (y + 1)) - (log (y + 1) - log y))
    (g' := fun y => -1 / (2 * y ^ 2 * (y + 1) ^ 2)) (fun y hy => ?_) (fun y hy => ?_) ?_ hx
  · linarith
  · have h1 : HasDerivAt (fun y : ℝ => 1 / (2 * y)) (-(2 * 1) / (2 * y) ^ 2) y := by
      simpa using ((hasDerivAt_id' y).const_mul 2).fun_inv (by positivity)
    have h2 : HasDerivAt (fun y : ℝ => 1 / (2 * (y + 1))) (-(2 * 1) / (2 * (y + 1)) ^ 2) y := by
      simpa using (((hasDerivAt_id' y).add_const 1).const_mul 2).fun_inv (by positivity)
    convert (h1.fun_add h2).fun_sub (log_step_slope hy) using 1
    field_simp
    ring
  · exact div_neg_of_neg_of_pos (by norm_num) (by positivity)
  · have h1 : Tendsto (fun y : ℝ => 1 / (2 * y)) atTop (𝓝 0) := by
      have := (tendsto_id.const_mul_atTop (by norm_num : (0 : ℝ) < 2)).inv_tendsto_atTop
      exact this.congr fun y => by simp
    have h2 : Tendsto (fun y : ℝ => 1 / (2 * (y + 1))) atTop (𝓝 0) :=
      h1.comp (tendsto_atTop_add_const_right _ 1 tendsto_id)
    simpa using (h1.add h2).sub (tendsto_log_comp_add_sub_log 1)

/-- The upper bound of `gap`. -/
noncomputable def cap (x : ℝ) : ℝ := (6 * x ^ 2 + 4 * x + 1) / (x * (12 * x ^ 2 + 6 * x + 1))

lemma cap_nonneg {x : ℝ} (hx : 0 < x) : 0 ≤ cap x := by unfold cap; positivity

lemma cap_le {x : ℝ} (hx : 0 < x) : cap x ≤ 1 / x := by
  unfold cap
  rw [div_le_div_iff₀ (by positivity) hx]
  nlinarith [pow_pos hx 3, pow_pos hx 2]

lemma cap_slope {x : ℝ} (hx : 0 < x) : HasDerivAt cap
    (((12 * x + 4) * (x * (12 * x ^ 2 + 6 * x + 1)) - (6 * x ^ 2 + 4 * x + 1) * (36 * x ^ 2 + 12 * x + 1))
      / (x * (12 * x ^ 2 + 6 * x + 1)) ^ 2) x := by
  have h1 : HasDerivAt (fun x : ℝ => 6 * x ^ 2 + 4 * x + 1) (12 * x + 4) x := by
    have := ((((hasDerivAt_id' x).fun_pow 2).const_mul 6).fun_add ((hasDerivAt_id' x).const_mul 4)).add_const 1
    convert this using 1; push_cast; ring
  have h2 : HasDerivAt (fun x : ℝ => x * (12 * x ^ 2 + 6 * x + 1)) (36 * x ^ 2 + 12 * x + 1) x := by
    have := (hasDerivAt_id' x).fun_mul
      ((((((hasDerivAt_id' x).fun_pow 2).const_mul 12).fun_add ((hasDerivAt_id' x).const_mul 6)).add_const 1))
    convert this using 1; push_cast; ring
  exact h1.fun_div h2 (by positivity)

lemma inv_tendsto : Tendsto (fun x : ℝ => 1 / x) atTop (𝓝 0) := by simpa using tendsto_inv_atTop_zero

lemma cap_tendsto : Tendsto cap atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds inv_tendsto ?_ ?_ <;>
    filter_upwards [eventually_gt_atTop 0] with x hx
  exacts [cap_nonneg hx, cap_le hx]

lemma step_lt_cap {x : ℝ} (hx : 0 < x) : 1 / x - (log (x + 1) - log x) < cap x - cap (x + 1) := by
  have := pos_of_falls (g := fun y => cap y - cap (y + 1) - 1 / y + (log (y + 1) - log y))
    (g' := fun y => -((576 * y ^ 5 + 5040 * y ^ 4 + 11496 * y ^ 3 + 10152 * y ^ 2 + 3432 * y + 361)
      / (y * (y + 1) ^ 2 * (12 * y ^ 2 + 6 * y + 1) ^ 2 * (12 * y ^ 2 + 30 * y + 19) ^ 2)))
    (fun y hy => ?_) (fun y hy => ?_) ?_ hx
  · linarith
  · have h2 : HasDerivAt (fun y => cap (y + 1)) _ y := (cap_slope (by linarith : 0 < y + 1)).comp_add_const y 1
    have h3 : HasDerivAt (fun y : ℝ => 1 / y) (-(y ^ 2)⁻¹) y := by simpa using hasDerivAt_inv hy.ne'
    convert (((cap_slope hy).fun_sub h2).fun_sub h3).fun_add (log_step_slope hy) using 1
    have e : 12 * (y + 1) ^ 2 + 6 * (y + 1) + 1 = 12 * y ^ 2 + 30 * y + 19 := by ring
    rw [e]
    field_simp
    ring
  · exact neg_neg_of_pos (by positivity)
  · have h2 : Tendsto (fun y : ℝ => cap (y + 1)) atTop (𝓝 0) :=
      cap_tendsto.comp (tendsto_atTop_add_const_right _ 1 tendsto_id)
    simpa using ((cap_tendsto.sub h2).sub inv_tendsto).add (tendsto_log_comp_add_sub_log 1)

lemma gap_gt {x : ℝ} (hx : 0 < x) : 1 / (2 * x) < gap x := by
  have := pos_of_steps (h := fun y => gap y - 1 / (2 * y)) (b := fun y => -(1 / 2 * (1 / y))) (fun y hy => ?_) ?_
    (fun y hy => ?_) hx
  · linarith
  · have h1 := gap_step hy
    have h2 := log_step_lt hy
    have h3 : 1 / y = 1 / (2 * y) + 1 / (2 * y) := by field_simp; norm_num
    show gap (y + 1) - 1 / (2 * (y + 1)) < gap y - 1 / (2 * y)
    linarith
  · have := (inv_tendsto.const_mul (1 / 2)).neg
    rwa [mul_zero, neg_zero] at this
  · have h1 := gap_nonneg hy
    have h3 : 1 / (2 * y) = 1 / 2 * (1 / y) := by field_simp
    show -(1 / 2 * (1 / y)) ≤ gap y - 1 / (2 * y)
    linarith

lemma gap_lt {x : ℝ} (hx : 0 < x) : gap x < cap x := by
  have := pos_of_steps (h := fun y => cap y - gap y) (b := fun y => -(1 / y)) (fun y hy => ?_) ?_
    (fun y hy => ?_) hx
  · linarith
  · have h1 := gap_step hy
    have h2 := step_lt_cap hy
    show cap (y + 1) - gap (y + 1) < cap y - gap y
    linarith
  · simpa using inv_tendsto.neg
  · have h1 := gap_le hy
    have h2 := cap_nonneg hy
    show -(1 / y) ≤ cap y - gap y
    linarith

/-- The slope of `psi` is above that of `log` by more than `cap x / x`. -/
lemma psi_slope_gt {x : ℝ} (hx : 0 < x) : 1 / x + cap x / x < deriv psi x := by
  have := pos_of_steps (h := fun y => deriv psi y - 1 / y - cap y / y)
    (b := fun y => -(1 / y) - 1 / y * (1 / y)) (fun y hy => ?_) ?_ (fun y hy => ?_) hx
  · linarith
  · have h1 := psi_slope_step hy
    show deriv psi (y + 1) - 1 / (y + 1) - cap (y + 1) / (y + 1) < deriv psi y - 1 / y - cap y / y
    rw [h1]
    have : 1 / y ^ 2 - 1 / y + 1 / (y + 1) - cap y / y + cap (y + 1) / (y + 1)
        = (36 * y ^ 3 + 108 * y ^ 2 + 98 * y + 19)
          / (y * (y + 1) ^ 2 * (12 * y ^ 2 + 6 * y + 1) * (12 * y ^ 2 + 30 * y + 19)) := by
      unfold cap
      have e : 12 * (y + 1) ^ 2 + 6 * (y + 1) + 1 = 12 * y ^ 2 + 30 * y + 19 := by ring
      rw [e]
      field_simp
      ring
    have h2 : 0 < 1 / y ^ 2 - 1 / y + 1 / (y + 1) - cap y / y + cap (y + 1) / (y + 1) := by
      rw [this]; positivity
    linarith
  · simpa using inv_tendsto.neg.sub (inv_tendsto.mul inv_tendsto)
  · have h1 := psi_slope_nonneg hy
    have h2 : cap y / y ≤ 1 / y * (1 / y) := by
      rw [div_eq_mul_one_div]; gcongr; exact cap_le hy
    show -(1 / y) - 1 / y * (1 / y) ≤ deriv psi y - 1 / y - cap y / y
    linarith

/-- `k * (log k - psi k)` falls. -/
lemma mul_gap_anti : StrictAntiOn (fun x => x * gap x) (Ioi 0) := by
  have hd : ∀ x, 0 < x → HasDerivAt (fun x => x * gap x) (1 * gap x + x * (x⁻¹ - deriv psi x)) x := fun x hx =>
    (hasDerivAt_id' x).fun_mul ((hasDerivAt_log hx.ne').fun_sub (psi_differentiable hx).hasDerivAt)
  refine strictAntiOn_of_deriv_neg (convex_Ioi 0) (fun y hy => (hd y hy).continuousAt.continuousWithinAt) ?_
  intro x hx
  rw [interior_Ioi] at hx
  have hx : 0 < x := hx
  rw [(hd x hx).deriv]
  have h1 := mul_lt_mul_of_pos_left (psi_slope_gt hx) hx
  have h2 : x * (1 / x + cap x / x) = 1 + cap x := by field_simp
  have h3 := gap_lt hx
  have h4 : x * (x⁻¹ - deriv psi x) = 1 - x * deriv psi x := by field_simp
  rw [h4]
  linarith

lemma mul_gap_gt {x : ℝ} (hx : 0 < x) : 1 / 2 < x * gap x := by
  have := mul_lt_mul_of_pos_left (gap_gt hx) hx
  have h2 : x * (1 / (2 * x)) = 1 / 2 := by field_simp
  linarith

lemma mul_gap_lt {x : ℝ} (hx : 0 < x) : x * gap x < 1 := by
  have h1 := mul_gap_anti (mem_Ioi.2 (half_pos hx)) (mem_Ioi.2 hx) (by linarith)
  have h2 := mul_le_mul_of_nonneg_left (gap_le (half_pos hx)) (half_pos hx).le
  have h3 : x / 2 * (1 / (x / 2)) = 1 := by field_simp
  have h1 : x * gap x < x / 2 * gap (x / 2) := h1
  linarith

lemma mul_gap_zero : Tendsto (fun x => x * gap x) (𝓝[>] 0) (𝓝 1) := by
  have h1 : Tendsto (fun x => log x * x - x * psi (x + 1) + 1) (𝓝[>] 0) (𝓝 1) := by
    have a : Tendsto (fun x : ℝ => log x * x) (𝓝[>] 0) (𝓝 0) := by
      simpa using tendsto_log_mul_rpow_nhdsGT_zero (r := 1) one_pos
    have b : Tendsto (fun x : ℝ => x * psi (x + 1)) (𝓝[>] 0) (𝓝 0) := by
      have c : ContinuousAt psi ((0 : ℝ) + 1) := (psi_differentiable (by norm_num)).continuousAt
      have d : ContinuousAt (fun x : ℝ => x * psi (x + 1)) 0 :=
        continuousAt_id.mul (ContinuousAt.comp (f := fun x : ℝ => x + 1) c (by fun_prop))
      have := d.tendsto
      simp only [zero_mul] at this
      exact this.mono_left nhdsWithin_le_nhds
    simpa using (a.sub b).add_const 1
  refine h1.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with x hx
  have hx : 0 < x := hx
  unfold gap
  rw [psi_step hx]
  field_simp
  ring

lemma mul_gap_top : Tendsto (fun x => x * gap x) atTop (𝓝 (1 / 2)) := by
  have h1 : Tendsto (fun x : ℝ => 1 / 2 + 1 / x) atTop (𝓝 (1 / 2)) := by
    have := inv_tendsto.const_add (1 / 2)
    rwa [add_zero] at this
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds h1 ?_ ?_ <;>
    filter_upwards [eventually_gt_atTop 0] with x hx
  · exact (mul_gap_gt hx).le
  · refine (mul_le_mul_of_nonneg_left (gap_lt hx).le hx.le).trans ?_
    unfold cap
    rw [← sub_nonneg]
    have : 1 / 2 + 1 / x - x * ((6 * x ^ 2 + 4 * x + 1) / (x * (12 * x ^ 2 + 6 * x + 1)))
        = (22 * x ^ 2 + 11 * x + 2) / (2 * x * (12 * x ^ 2 + 6 * x + 1)) := by
      field_simp; ring
    rw [this]; positivity

/-- The part of the negative log-likelihood that a shape `exp v` gives (Lemma 3 of the page). -/
noncomputable def rho (v : ℝ) : ℝ := logG (exp v) - exp v * v + exp v

/-- The slope of `rho`. -/
noncomputable def rhoSlope (v : ℝ) : ℝ := exp v * (psi (exp v) - log (exp v))

lemma rhoSlope_eq (v : ℝ) : rhoSlope v = -(exp v * gap (exp v)) := by unfold rhoSlope gap; ring

/-- **Lemma 3 (the slope)** of degradation_joint.rst. The slope of `rho` at `v` is `k (psi k - log k)`, `k = exp v`. -/
theorem gamma_rho_hasDerivAt (v : ℝ) : HasDerivAt rho (rhoSlope v) v := by
  have h1 : HasDerivAt (fun v => logG (exp v)) (psi (exp v) * exp v) v :=
    (hasDerivAt_logG (exp_pos v)).comp v (hasDerivAt_exp v)
  have := (h1.fun_sub ((hasDerivAt_exp v).fun_mul (hasDerivAt_id' v))).fun_add (hasDerivAt_exp v)
  refine this.congr_deriv ?_
  unfold rhoSlope
  rw [log_exp]; ring

/-- **Lemma 3 (it rises)** of degradation_joint.rst. The slope rises strictly, -/
theorem gamma_rho_slope_rises : StrictMono rhoSlope := by
  intro a b h
  rw [rhoSlope_eq, rhoSlope_eq]
  exact neg_lt_neg (mul_gap_anti (mem_Ioi.2 (exp_pos a)) (mem_Ioi.2 (exp_pos b)) (exp_lt_exp.2 h))

/-- **Lemma 3 (from -1)** of degradation_joint.rst. from -1, far to the left, -/
theorem gamma_rho_slope_left : Tendsto rhoSlope atBot (𝓝 (-1)) := by
  have : Tendsto exp atBot (𝓝[>] 0) := tendsto_exp_atBot_nhdsGT
  exact ((mul_gap_zero.comp this).neg).congr fun v => (rhoSlope_eq v).symm

/-- **Lemma 3 (to -1/2)** of degradation_joint.rst. to -1/2, far to the right, -/
theorem gamma_rho_slope_right : Tendsto rhoSlope atTop (𝓝 (-(1 / 2))) :=
  ((mul_gap_top.comp tendsto_exp_atTop).neg).congr fun v => (rhoSlope_eq v).symm

/-- and stays strictly between the two. -/
theorem gamma_rho_slope_between (v : ℝ) : -1 < rhoSlope v ∧ rhoSlope v < -(1 / 2) := by
  rw [rhoSlope_eq]
  have h1 := mul_gap_gt (exp_pos v)
  have h2 := mul_gap_lt (exp_pos v)
  constructor <;> linarith

lemma rho_continuous : Continuous rho :=
  continuous_iff_continuousAt.2 fun v => (gamma_rho_hasDerivAt v).continuousAt

/-- **Lemma 3 (convex)** of degradation_joint.rst. `rho` is convex, strictly, -/
theorem gamma_rho_convex : StrictConvexOn ℝ univ rho := by
  refine StrictMonoOn.strictConvexOn_of_deriv convex_univ rho_continuous.continuousOn ?_
  have : deriv rho = rhoSlope := funext fun v => (gamma_rho_hasDerivAt v).deriv
  rw [this]
  exact gamma_rho_slope_rises.strictMonoOn _

/-- **Lemma 3 (falls)** of degradation_joint.rst. and falls. -/
theorem gamma_rho_falls : StrictAnti rho :=
  strictAnti_of_hasDerivAt_neg gamma_rho_hasDerivAt fun v => by linarith [(gamma_rho_slope_between v).2]

lemma rho_half_anti : StrictAnti fun v => rho v + v / 2 := by
  have hd : ∀ v, HasDerivAt (fun v => rho v + v / 2) (rhoSlope v + 1 / 2) v := fun v =>
    (gamma_rho_hasDerivAt v).fun_add ((hasDerivAt_id' v).div_const 2)
  exact strictAnti_of_hasDerivAt_neg hd fun v => by linarith [(gamma_rho_slope_between v).2]

/-- **Lemma 3 (Stirling)** of degradation_joint.rst. `rho v + v / 2` falls to `log (sqrt (2 pi))`. -/
theorem gamma_rho_stirling : Tendsto (fun v => rho v + v / 2) atTop (𝓝 (log √(2 * π))) := by
  have ht : Tendsto (fun n : ℕ => log (n : ℝ)) atTop atTop := tendsto_log_atTop.comp tendsto_natCast_atTop_atTop
  refine (tendsto_iff_tendsto_subseq_of_antitone rho_half_anti.antitone ht).2 ?_
  have h1 : Tendsto (fun n => log (Stirling.stirlingSeq n) + log √2) atTop (𝓝 (log √π + log √2)) :=
    ((continuousAt_log (by positivity)).tendsto.comp Stirling.tendsto_stirlingSeq_sqrt_pi).add_const _
  have e : log √(2 * π) = log √π + log √2 := by
    rw [sqrt_mul (by norm_num), log_mul (by positivity) (by positivity), add_comm]
  rw [e]
  refine h1.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hf : logG n = log (n.factorial : ℝ) - log n := by
    have := logG_step hn'
    unfold logG at this ⊢
    rw [Gamma_nat_eq_factorial] at this
    linarith
  simp only [Function.comp]
  unfold rho
  rw [exp_log hn', hf, Stirling.log_stirlingSeq_formula, log_sqrt (by norm_num), log_mul (by norm_num) hn'.ne',
    log_div hn'.ne' (exp_pos 1).ne', log_exp]
  ring

/-- **Lemma 3 (the lower bound)** of degradation_joint.rst. `rho v ≥ - v / 2`, and more. -/
theorem gamma_rho_ge (v : ℝ) : -v / 2 + log √(2 * π) ≤ rho v := by
  have := rho_half_anti.antitone.le_of_tendsto gamma_rho_stirling v
  linarith

lemma log_sqrt_pos : 0 < log √(2 * π) := by
  refine log_pos ?_
  rw [lt_sqrt (by norm_num)]
  nlinarith [pi_gt_three]

lemma rho_ge_half (v : ℝ) : -v / 2 ≤ rho v := by linarith [gamma_rho_ge v, log_sqrt_pos]

/-- **Lemma 3 (to infinity)** of degradation_joint.rst. `rho` tends to infinity on the left. -/
theorem gamma_rho_left : Tendsto rho atBot atTop := by
  refine tendsto_atTop_mono rho_ge_half ?_
  exact (tendsto_neg_atBot_atTop).atTop_div_const (by norm_num)

/-- `rho` tends to minus infinity on the right. -/
theorem gamma_rho_right : Tendsto rho atTop atBot := by
  have : rho = fun v => (rho v + v / 2) + -(v / 2) := by funext v; ring
  rw [this]
  exact gamma_rho_stirling.add_atBot (tendsto_neg_atTop_atBot.comp (tendsto_id.atTop_div_const (by norm_num)))

end Surpyval.DegradationGammaShape

#print axioms Surpyval.DegradationGammaShape.gamma_rho_hasDerivAt
#print axioms Surpyval.DegradationGammaShape.gamma_rho_slope_rises
#print axioms Surpyval.DegradationGammaShape.gamma_rho_slope_left
#print axioms Surpyval.DegradationGammaShape.gamma_rho_slope_right
#print axioms Surpyval.DegradationGammaShape.gamma_rho_convex
#print axioms Surpyval.DegradationGammaShape.gamma_rho_falls
#print axioms Surpyval.DegradationGammaShape.gamma_rho_stirling
#print axioms Surpyval.DegradationGammaShape.gamma_rho_ge
#print axioms Surpyval.DegradationGammaShape.gamma_rho_left
