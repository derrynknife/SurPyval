import SurpyvalProofs.MeasureOffsetMomentsSkew

/-!
# The time since a late entry, by the hazard that is left: `(1 + w s) ^ t - 1` and its ends

For Theorem 4 of `docs/proofs/moments_offset_windows.rst`: the functions `R` of its proof. `bend w t s = (1 + w s) ^ t - 1`, and its ends are `power t s = s ^ t`, `logRun w s = log (1 + w s)` and
`expRun w s = exp (w s) - 1`. `spread R` is the standard deviation of `R S` over its mean, for an Exponential `S` of the mean 1, and `skewP R` its skewness.

* `higher_slope_spread`: of two such functions the one whose slope has the higher log-slope everywhere has the higher spread ("One `t`" in the proof). So the spread strictly rises with `w` for `t > 1` and
  strictly falls for `t < 1`, towards that of `power t`; that of `power t` strictly rises with `t`, that of `logRun w` falls and that of `expRun w` rises with `w`.
* `skew_bend_lt`: with the same spread the skewness strictly rises with `t` ("Two of them"). `skew_power_lt`: the skewness of a Weibull strictly rises with `t = 1 / β`.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.MeasureOffsetMomentsCurves

open MeasureOffsetMomentsTurns MeasureOffsetMomentsPlace MeasureOffsetMomentsSkew

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## The functions -/

/-- `R_{w,t}` of the page. -/
noncomputable def bend (w t s : ℝ) : ℝ := (1 + w * s) ^ t - 1

/-- `R_{∞,t}`: an offset at the entry. -/
noncomputable def power (t s : ℝ) : ℝ := s ^ t

/-- `R_{w,0}`. -/
noncomputable def logRun (w s : ℝ) : ℝ := log (1 + w * s)

/-- `R_{w,∞}`. -/
noncomputable def expRun (w s : ℝ) : ℝ := exp (w * s) - 1

/-- The standard deviation over the mean. -/
noncomputable def spread (R : ℝ → ℝ) : ℝ := √(mom R 2 - mom R 1 ^ 2) / mom R 1

/-- The skewness. -/
noncomputable def skewP (R : ℝ → ℝ) : ℝ := skewBy (mom R 1) (mom R 2) (mom R 3)

/-- What is used of such a function: it is 0 at 0, has a slope above 0, and the log of the slope has the slope `κ`. -/
structure Curve (Q κ : ℝ → ℝ) : Prop where
  meas : Measurable Q
  zero : Tendsto Q (𝓝[>] 0) (𝓝 0)
  slope : ∃ q : ℝ → ℝ, ∀ s, 0 < s → 0 < q s ∧ HasDerivAt Q (q s) s ∧ HasDerivAt (fun s => log (q s)) (κ s) s

section Curves

variable {Q Q₁ Q₂ κ κ₁ κ₂ : ℝ → ℝ}

lemma Curve.rising (c : Curve Q κ) : Rising Q := by
  obtain ⟨q, h⟩ := c.slope
  have hc : ContinuousOn Q (Ioi 0) := fun s hs => (h s hs).2.1.continuousAt.continuousWithinAt
  refine ⟨c.meas, hc, strictMonoOn_of_deriv_pos (convex_Ioi 0) hc fun s hs => ?_⟩
  rw [interior_Ioi] at hs
  rw [(h s hs).2.1.deriv]; exact (h s hs).1

lemma Curve.pos (c : Curve Q κ) {s : ℝ} (hs : 0 < s) : 0 < Q s := by
  have m := c.rising.mono
  have h2 : 0 < s / 2 := by linarith
  refine lt_of_le_of_lt ?_ (m h2 hs (half_lt_self hs))
  refine le_of_tendsto c.zero ?_
  filter_upwards [Ioo_mem_nhdsGT h2] with x hx using (m hx.1 h2 hx.2).le

lemma Curve.times (c : Curve Q κ) {d : ℝ} (hd : 0 < d) : Curve (fun s => d * Q s) κ := by
  obtain ⟨q, h⟩ := c.slope
  refine ⟨c.meas.const_mul d, by simpa using c.zero.const_mul d, fun s => d * q s, fun s hs => ⟨mul_pos hd (h s hs).1, (h s hs).2.1.const_mul d, ?_⟩⟩
  refine ((h s hs).2.2.const_add (log d)).congr_of_eventuallyEq ?_
  filter_upwards [Ioi_mem_nhds hs] with x hx
  exact log_mul hd.ne' (h x hx).1.ne'

lemma Curve.mean_pos (c : Curve Q κ) (i : Integrable (fun s => Q s ^ 2) expo) : 0 < mom Q 1 := by
  have i1 := pow_lower c.meas (show 1 ≤ 2 by norm_num) i
  have n : 0 ≤ᵐ[expo] fun s => Q s ^ 1 := by filter_upwards [expo_after] with s hs using by simpa using (c.pos hs).le
  refine lt_of_le_of_ne (integral_nonneg_of_ae n) fun e => ?_
  have z := (integral_eq_zero_iff_of_nonneg_ae n i1).mp e.symm
  have f : ∀ᵐ s ∂expo, False := by
    filter_upwards [z, expo_after] with s h1 h2
    simp only [Pi.zero_apply, pow_one] at h1
    exact (c.pos h2).ne' h1
  obtain ⟨-, h⟩ := f.exists
  exact h

lemma Curve.sub_slopes (c₁ : Curve Q₁ κ₁) (c₂ : Curve Q₂ κ₂) : ∃ q₁ q₂, Slopes Q₁ Q₂ q₁ q₂ fun s => κ₁ s - κ₂ s := by
  obtain ⟨q₁, h₁⟩ := c₁.slope
  obtain ⟨q₂, h₂⟩ := c₂.slope
  exact ⟨q₁, q₂, fun s hs => (h₁ s hs).2.1, fun s hs => (h₂ s hs).2.1, fun s hs => (h₁ s hs).1, fun s hs => (h₂ s hs).1, fun s hs => (h₁ s hs).2.2.sub (h₂ s hs).2.2⟩

/-- If the difference takes turns at `k + 1` points, that of the log-slopes does at `k`. -/
lemma Curve.turns (c₁ : Curve Q₁ κ₁) (c₂ : Curve Q₂ κ₂) {σ : ℝ} {k : ℕ} (h : TurnsFrom σ (k + 1) (fun s => Q₁ s - Q₂ s) (Ioi 0)) :
    TurnsFrom (-σ) k (fun s => κ₁ s - κ₂ s) (Ioi 0) := by
  obtain ⟨q₁, q₂, H⟩ := c₁.sub_slopes c₂
  exact slopes_from_left H (by simpa using c₁.zero.sub c₂.zero) h

/-- Two that are the same function have the same log-slope. -/
lemma Curve.same (c₁ : Curve Q₁ κ₁) (c₂ : Curve Q₂ κ₂) (e : ∀ s, 0 < s → Q₁ s = Q₂ s) {s : ℝ} (hs : 0 < s) : κ₁ s = κ₂ s := by
  obtain ⟨q₁, h₁⟩ := c₁.slope
  obtain ⟨q₂, h₂⟩ := c₂.slope
  have near : ∀ x : ℝ, 0 < x → ∀ᶠ y in 𝓝 x, 0 < y := fun x hx => Ioi_mem_nhds hx
  have q : ∀ x, 0 < x → q₁ x = q₂ x := fun x hx =>
    (h₁ x hx).2.1.unique ((h₂ x hx).2.1.congr_of_eventuallyEq (by filter_upwards [near x hx] with y hy using e y hy))
  exact (h₁ s hs).2.2.unique ((h₂ s hs).2.2.congr_of_eventuallyEq (by filter_upwards [near s hs] with y hy using by rw [q y hy]))

/-- **The higher log-slope has the higher spread.** -/
theorem higher_slope_spread (c₁ : Curve Q₁ κ₁) (c₂ : Curve Q₂ κ₂) (i₁ : Integrable (fun s => Q₁ s ^ 2) expo) (i₂ : Integrable (fun s => Q₂ s ^ 2) expo) (h : ∀ s, 0 < s → κ₁ s < κ₂ s) :
    spread Q₁ < spread Q₂ := by
  have m1 := c₁.mean_pos i₁
  have m2 := c₂.mean_pos i₂
  have v1 := rising_var c₁.rising i₁
  have v2 := rising_var c₂.rising i₂
  set M₁ := mom Q₁ 1
  set M₂ := mom Q₂ 1
  have d1 := c₁.times (inv_pos.mpr m1)
  have d2 := c₂.times (inv_pos.mpr m2)
  have pw : ∀ (Q : ℝ → ℝ) (d : ℝ) (k : ℕ), mom (fun s => d * Q s) k = d ^ k * mom Q k := fun Q d k => by
    simp only [mom, mul_pow]; rw [integral_const_mul]
  have sq : ∀ (Q : ℝ → ℝ) (d : ℝ), Integrable (fun s => Q s ^ 2) expo → Integrable (fun s => (d * Q s) ^ 2) expo := fun Q d i => by
    simp only [mul_pow]; exact i.const_mul _
  have k := square_below (Q₁ := fun s => M₁⁻¹ * Q₁ s) (Q₂ := fun s => M₂⁻¹ * Q₂ s) d1.rising d2.rising (sq _ _ i₁) (sq _ _ i₂)
    (by rw [pw, pw, pow_one, pow_one, inv_mul_cancel₀ m1.ne', inv_mul_cancel₀ m2.ne'])
    (by
      by_contra q
      push Not at q
      exact (h 1 one_pos).ne (d1.same d2 q one_pos))
    (fun q => by
      obtain ⟨z, -, hz⟩ := d1.turns d2 q
      have := hz 0 (by norm_num)
      have := h _ this.1
      simp only [pow_zero] at *
      linarith)
  rw [pw, pw, inv_pow, inv_pow, inv_mul_eq_div, inv_mul_eq_div] at k
  have e : ∀ {M V : ℝ}, 0 < M → √(V - M ^ 2) / M = √(V / M ^ 2 - 1) := fun {M V} hM => by
    rw [show V / M ^ 2 - 1 = (V - M ^ 2) / M ^ 2 by field_simp, sqrt_div' _ (by positivity), sqrt_sq hM.le]
  rw [spread, spread, e m1, e m2]
  refine sqrt_lt_sqrt ?_ (by linarith)
  rw [show mom Q₁ 2 / M₁ ^ 2 - 1 = (mom Q₁ 2 - M₁ ^ 2) / M₁ ^ 2 by field_simp]
  positivity

lemma mom_times (Q : ℝ → ℝ) (d : ℝ) (k : ℕ) : mom (fun s => d * Q s) k = d ^ k * mom Q k := by
  simp only [mom, mul_pow]; rw [integral_const_mul]

/-- A factor above 0 changes neither the spread nor the skewness. -/
lemma spread_times (Q : ℝ → ℝ) {d : ℝ} (hd : 0 < d) : spread (fun s => d * Q s) = spread Q := by
  rw [spread, spread, mom_times, mom_times, pow_one, show d ^ 2 * mom Q 2 - (d * mom Q 1) ^ 2 = d ^ 2 * (mom Q 2 - mom Q 1 ^ 2) by ring, sqrt_mul (by positivity), sqrt_sq hd.le]
  exact mul_div_mul_left _ _ hd.ne'

lemma skew_times (Q : ℝ → ℝ) {d : ℝ} (hd : 0 < d) : skewP (fun s => d * Q s) = skewP Q := by
  rw [skewP, skewP, mom_times, mom_times, mom_times, skewBy, skewBy, pow_one, show d ^ 2 * mom Q 2 - (d * mom Q 1) ^ 2 = d ^ 2 * (mom Q 2 - mom Q 1 ^ 2) by ring,
    sqrt_mul (by positivity), sqrt_sq hd.le,
    show d ^ 3 * mom Q 3 - 3 * (d * mom Q 1) * (d ^ 2 * mom Q 2) + 2 * (d * mom Q 1) ^ 3 = d ^ 3 * (mom Q 3 - 3 * mom Q 1 * mom Q 2 + 2 * mom Q 1 ^ 3) by ring, mul_pow]
  exact mul_div_mul_left _ _ (by positivity)

/-! ## The skewness of two with one mean and one standard deviation -/

/-- Moved and scaled to the mean 0 and the standard deviation 1. -/
noncomputable def unit (Q : ℝ → ℝ) (s : ℝ) : ℝ := -(mom Q 1 / √(mom Q 2 - mom Q 1 ^ 2)) + (√(mom Q 2 - mom Q 1 ^ 2))⁻¹ * Q s

lemma unit_rising (h : Rising Q) (i : Integrable (fun s => Q s ^ 3) expo) : Rising (unit Q) ∧ Integrable (fun s => unit Q s ^ 3) expo ∧ mom (unit Q) 1 = 0 ∧ mom (unit Q) 2 = 1 ∧
    mom (unit Q) 3 = skewP Q := by
  have v := rising_var h (pow_lower h.meas (by norm_num) i)
  have s0 := sqrt_pos.mpr v
  have d0 := inv_pos.mpr s0
  have r : Rising (unit Q) := ⟨(h.meas.const_mul _).const_add _, continuousOn_const.add (continuousOn_const.mul h.cont), fun s hs s' hs' l => by
    have := mul_lt_mul_of_pos_left (h.mono hs hs' l) d0
    unfold unit; linarith⟩
  obtain ⟨e1, e2, e3⟩ := mom_line h.meas (-(mom Q 1 / √(mom Q 2 - mom Q 1 ^ 2))) (√(mom Q 2 - mom Q 1 ^ 2))⁻¹ i
  obtain ⟨f1, f2⟩ := line_three (-(mom Q 1 / √(mom Q 2 - mom Q 1 ^ 2))) (m₃ := mom Q 3) d0 v
  have z : -(mom Q 1 / √(mom Q 2 - mom Q 1 ^ 2)) + (√(mom Q 2 - mom Q 1 ^ 2))⁻¹ * mom Q 1 = 0 := by ring
  have o : (√(mom Q 2 - mom Q 1 ^ 2))⁻¹ ^ 2 * (mom Q 2 - mom Q 1 ^ 2) = 1 := by rw [inv_pow, sq_sqrt v.le, inv_mul_cancel₀ v.ne']
  refine ⟨r, ?_, e1.trans z, ?_, ?_⟩
  · have i1 := pow_lower h.meas (show 1 ≤ 3 by norm_num) i
    have i2 := pow_lower h.meas (show 2 ≤ 3 by norm_num) i
    have e : ∀ c d : ℝ, ∀ s, (c + d * Q s) ^ 3 = c ^ 3 + 3 * c ^ 2 * d * Q s ^ 1 + 3 * c * d ^ 2 * Q s ^ 2 + d ^ 3 * Q s ^ 3 := fun c d s => by ring
    unfold unit
    simp only [e]
    exact (((integrable_const _).add (i1.const_mul _)).add (i2.const_mul _)).add (i.const_mul _)
  · rw [z, o] at f1
    change mom (fun s => _ + _ * Q s) 2 = 1
    rw [e2]; linarith
  · rw [z, o] at f1
    have f1' := f1
    rw [sub_eq_iff_eq_add] at f1
    change mom (fun s => _ + _ * Q s) 3 = _
    rw [e3, skewP, ← f2, z, f1, skewBy]
    norm_num

/-- **The skewness rises**, if the difference of the two, moved and scaled, never takes turns at three points from above 0. -/
theorem skew_lt (h₁ : Rising Q₁) (h₂ : Rising Q₂) (i₁ : Integrable (fun s => Q₁ s ^ 3) expo) (i₂ : Integrable (fun s => Q₂ s ^ 3) expo)
    (hne : ∃ s, 0 < s ∧ unit Q₁ s ≠ unit Q₂ s) (hn : ¬TurnsFrom 1 3 (fun s => unit Q₁ s - unit Q₂ s) (Ioi 0)) : skewP Q₁ < skewP Q₂ := by
  obtain ⟨a1, a2, a3, a4, a5⟩ := unit_rising h₁ i₁
  obtain ⟨b1, b2, b3, b4, b5⟩ := unit_rising h₂ i₂
  have := cube_below a1 b1 a2 b2 (a3.trans b3.symm) (a4.trans b4.symm) hne hn
  rwa [a5, b5] at this

/-- Far out the second is larger. -/
lemma far_out (h₂ : Rising Q₂) (i₂ : Integrable (fun s => Q₂ s ^ 3) expo) {p : ℝ} (hp : 0 < p) (l₁ : Tendsto (fun s => Q₁ s / s ^ p) atTop (𝓝 0))
    (l₂ : Tendsto (fun s => Q₂ s / s ^ p) atTop atTop) : ∀ᶠ s in atTop, unit Q₁ s < unit Q₂ s := by
  have v := rising_var h₂ (pow_lower h₂.meas (by norm_num) i₂)
  have d0 := inv_pos.mpr (sqrt_pos.mpr v)
  have z : Tendsto (fun s : ℝ => (s ^ p)⁻¹) atTop (𝓝 0) := tendsto_inv_atTop_zero.comp (tendsto_rpow_atTop hp)
  have L1 : Tendsto (fun s => -(mom Q₁ 1 / √(mom Q₁ 2 - mom Q₁ 1 ^ 2)) * (s ^ p)⁻¹ + (√(mom Q₁ 2 - mom Q₁ 1 ^ 2))⁻¹ * (Q₁ s / s ^ p)) atTop (𝓝 0) := by
    simpa using (z.const_mul (-(mom Q₁ 1 / √(mom Q₁ 2 - mom Q₁ 1 ^ 2)))).add (l₁.const_mul (√(mom Q₁ 2 - mom Q₁ 1 ^ 2))⁻¹)
  have L2 : Tendsto (fun s => -(mom Q₂ 1 / √(mom Q₂ 2 - mom Q₂ 1 ^ 2)) * (s ^ p)⁻¹ + (√(mom Q₂ 2 - mom Q₂ 1 ^ 2))⁻¹ * (Q₂ s / s ^ p)) atTop atTop :=
    (z.const_mul (-(mom Q₂ 1 / √(mom Q₂ 2 - mom Q₂ 1 ^ 2)))).add_atTop (l₂.const_mul_atTop d0)
  filter_upwards [L1.eventually (gt_mem_nhds one_pos), L2.eventually (eventually_ge_atTop 1), eventually_gt_atTop 0] with s h1 h2 hs
  have q := rpow_pos_of_pos hs p
  have := h1.trans_le h2
  have := mul_lt_mul_of_pos_right this q
  have e : ∀ c d y : ℝ, (c * (s ^ p)⁻¹ + d * (y / s ^ p)) * s ^ p = c + d * y := fun c d y => by field_simp
  rw [e, e] at this; exact this

/-- If it takes turns at three points at most, and the second is larger far out, the second has the larger skewness. -/
lemma skew_by_turns (h₁ : Rising Q₁) (h₂ : Rising Q₂) (i₁ : Integrable (fun s => Q₁ s ^ 3) expo) (i₂ : Integrable (fun s => Q₂ s ^ 3) expo)
    (hf : ∀ᶠ s in atTop, unit Q₁ s < unit Q₂ s) (hn : ¬TurnsFrom 1 4 (fun s => unit Q₁ s - unit Q₂ s) (Ioi 0)) : skewP Q₁ < skewP Q₂ := by
  refine skew_lt h₁ h₂ i₁ i₂ ?_ fun ⟨z, hz, h⟩ => hn ?_
  · obtain ⟨s, h1, h2⟩ := (hf.and (eventually_gt_atTop 0)).exists
    exact ⟨s, h2, h1.ne⟩
  · obtain ⟨s, h1, h2⟩ := (hf.and (eventually_gt_atTop (z 2))).exists
    refine turns_snoc hz h (x := s) (lt_trans (mem_Ioi.mp (h 2 (by norm_num)).1) h2) (by norm_num; linarith) fun i hi => ?_
    interval_cases i
    · exact (hz 0 2 (by norm_num) (by norm_num)).trans h2
    · exact (hz 1 2 (by norm_num) (by norm_num)).trans h2
    · exact h2

end Curves

/-! ## They are such functions -/

lemma inner_pos {w s : ℝ} (hw : 0 ≤ w) (hs : 0 < s) : 0 < 1 + w * s := by positivity

lemma to_zero {f : ℝ → ℝ} (hf : ContinuousAt f 0) (h0 : f 0 = 0) : Tendsto f (𝓝[>] 0) (𝓝 0) := by
  have := hf.tendsto; rw [h0] at this; exact this.mono_left nhdsWithin_le_nhds

lemma bend_curve {w t : ℝ} (hw : 0 < w) (ht : 0 < t) : Curve (bend w t) fun s => (t - 1) * w / (1 + w * s) := by
  refine ⟨by unfold bend; fun_prop, to_zero ?_ (by simp [bend]), fun s => t * w * (1 + w * s) ^ (t - 1), fun s hs => ?_⟩
  · refine ContinuousAt.sub (ContinuousAt.rpow_const (by fun_prop) (Or.inl (by simp))) continuousAt_const
  · have p := inner_pos hw.le hs
    have d : HasDerivAt (fun s => 1 + w * s) w s := by simpa using ((hasDerivAt_id s).const_mul w).const_add 1
    refine ⟨by positivity, ((d.rpow_const (p := t) (Or.inl p.ne')).sub_const 1).congr_deriv (by ring), ?_⟩
    refine (((d.log p.ne').const_mul (t - 1)).const_add (log (t * w))).congr_of_eventuallyEq ?_ |>.congr_deriv (by ring)
    filter_upwards [Ioi_mem_nhds hs] with x hx
    have px := inner_pos hw.le hx
    rw [log_mul (by positivity) (rpow_pos_of_pos px _).ne', log_rpow px]

lemma power_curve {t : ℝ} (ht : 0 < t) : Curve (power t) fun s => (t - 1) / s := by
  refine ⟨by unfold power; fun_prop, to_zero (continuousAt_rpow_const _ _ (Or.inr ht.le)) (zero_rpow ht.ne'), fun s => t * s ^ (t - 1), fun s hs => ?_⟩
  refine ⟨by positivity, hasDerivAt_rpow_const (Or.inl hs.ne'), ?_⟩
  refine (((hasDerivAt_log hs.ne').const_mul (t - 1)).const_add (log t)).congr_of_eventuallyEq ?_ |>.congr_deriv (by ring)
  filter_upwards [Ioi_mem_nhds hs] with x hx
  rw [log_mul ht.ne' (rpow_pos_of_pos hx _).ne', log_rpow hx]

lemma logRun_curve {w : ℝ} (hw : 0 < w) : Curve (logRun w) fun s => -w / (1 + w * s) := by
  refine ⟨by unfold logRun; fun_prop, to_zero (ContinuousAt.log (by fun_prop) (by simp)) (by simp [logRun]), fun s => w / (1 + w * s), fun s hs => ?_⟩
  have p := inner_pos hw.le hs
  have d : HasDerivAt (fun s => 1 + w * s) w s := by simpa using ((hasDerivAt_id s).const_mul w).const_add 1
  refine ⟨by positivity, d.log p.ne', ?_⟩
  refine ((d.log p.ne').const_sub (log w)).congr_of_eventuallyEq ?_ |>.congr_deriv (by ring)
  filter_upwards [Ioi_mem_nhds hs] with x hx
  rw [log_div hw.ne' (inner_pos hw.le hx).ne']

lemma expRun_curve {w : ℝ} (hw : 0 < w) : Curve (expRun w) fun _ => w := by
  refine ⟨by unfold expRun; fun_prop, to_zero (by unfold expRun; fun_prop) (by simp [expRun]), fun s => w * exp (w * s), fun s _ => ?_⟩
  have d : HasDerivAt (fun s => w * s) w s := by simpa using (hasDerivAt_id s).const_mul w
  refine ⟨by positivity, (d.exp.sub_const 1).congr_deriv (by ring), ?_⟩
  refine (d.const_add (log w)).congr_of_eventuallyEq (Eventually.of_forall fun x => ?_)
  simp only
  rw [log_mul hw.ne' (exp_pos _).ne', log_exp]

/-! ## Their moments are finite -/

lemma bend_bound {w t s W T : ℝ} (hw : 0 < w) (ht : 0 < t) (hs : 0 < s) (hW : w ≤ W) (hT : t ≤ T) : |bend w t s| ≤ (1 + W) ^ T * (1 + s) ^ T := by
  have p := inner_pos hw.le hs
  have o : 1 ≤ (1 + w * s) ^ t := one_le_rpow (by nlinarith [mul_pos hw hs]) ht.le
  rw [bend, abs_of_nonneg (by linarith), ← mul_rpow (by linarith) (by linarith)]
  calc (1 + w * s) ^ t - 1 ≤ (1 + w * s) ^ t := by linarith
    _ ≤ (1 + w * s) ^ T := rpow_le_rpow_of_exponent_le (by nlinarith [mul_pos hw hs]) hT
    _ ≤ _ := rpow_le_rpow p.le (by nlinarith [mul_le_mul_of_nonneg_right hW hs.le]) (ht.le.trans hT)

lemma bend_pow {w t : ℝ} (hw : 0 < w) (ht : 0 < t) (k : ℕ) : Integrable (fun s => bend w t s ^ k) expo := by
  refine (growth_pow (C := (1 + w) ^ t) (q := t) k).mono' ((bend_curve hw ht).meas.pow_const k).aestronglyMeasurable ?_
  filter_upwards [expo_after] with s hs
  rw [norm_pow, Real.norm_eq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (bend_bound hw ht hs le_rfl le_rfl) k

lemma power_bound {t s T : ℝ} (ht : 0 < t) (hs : 0 < s) (hT : t ≤ T) : |power t s| ≤ 1 * (1 + s) ^ T := by
  rw [power, abs_of_nonneg (rpow_nonneg hs.le t), one_mul]
  exact (rpow_le_rpow hs.le (by linarith) ht.le).trans (rpow_le_rpow_of_exponent_le (by linarith) hT)

lemma power_pow {t : ℝ} (ht : 0 < t) (k : ℕ) : Integrable (fun s => power t s ^ k) expo := by
  refine (growth_pow (C := 1) (q := t) k).mono' ((power_curve ht).meas.pow_const k).aestronglyMeasurable ?_
  filter_upwards [expo_after] with s hs
  rw [norm_pow, Real.norm_eq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (power_bound ht hs le_rfl) k

lemma logRun_bound {w s : ℝ} (hw : 0 < w) (hs : 0 < s) : 0 < logRun w s ∧ logRun w s ≤ w * s := by
  have := log_le_sub_one_of_pos (inner_pos hw.le hs)
  exact ⟨log_pos (by nlinarith [mul_pos hw hs]), by unfold logRun; linarith⟩

lemma logRun_pow {w : ℝ} (hw : 0 < w) (k : ℕ) : Integrable (fun s => logRun w s ^ k) expo := by
  refine ((expo_pow k).const_mul (w ^ k)).mono' ((logRun_curve hw).meas.pow_const k).aestronglyMeasurable ?_
  filter_upwards [expo_after] with s hs
  obtain ⟨a, b⟩ := logRun_bound hw hs
  rw [norm_pow, Real.norm_eq_abs, abs_of_pos a, ← mul_pow]; exact pow_le_pow_left₀ a.le b k

/-! ## The spread -/

/-- For `t > 1` the spread strictly rises with `w`. -/
theorem spread_rises {t w₁ w₂ : ℝ} (ht : 1 < t) (h1 : 0 < w₁) (h : w₁ < w₂) : spread (bend w₁ t) < spread (bend w₂ t) := by
  have t0 : 0 < t := by linarith
  have h2 := h1.trans h
  refine higher_slope_spread (bend_curve h1 t0) (bend_curve h2 t0) (bend_pow h1 t0 2) (bend_pow h2 t0 2) fun s hs => ?_
  rw [mul_div_assoc, mul_div_assoc]
  refine mul_lt_mul_of_pos_left ?_ (by linarith)
  rw [div_lt_div_iff₀ (inner_pos h1.le hs) (inner_pos h2.le hs)]; nlinarith

/-- For `t < 1` it strictly falls. -/
theorem spread_falls {t w₁ w₂ : ℝ} (t0 : 0 < t) (ht : t < 1) (h1 : 0 < w₁) (h : w₁ < w₂) : spread (bend w₂ t) < spread (bend w₁ t) := by
  have h2 := h1.trans h
  refine higher_slope_spread (bend_curve h2 t0) (bend_curve h1 t0) (bend_pow h2 t0 2) (bend_pow h1 t0 2) fun s hs => ?_
  rw [mul_div_assoc, mul_div_assoc]
  refine mul_lt_mul_of_neg_left ?_ (by linarith)
  rw [div_lt_div_iff₀ (inner_pos h1.le hs) (inner_pos h2.le hs)]; nlinarith

/-- That of the Weibull with its offset at the entry lies beyond. -/
theorem spread_below_power {t w : ℝ} (ht : 1 < t) (hw : 0 < w) : spread (bend w t) < spread (power t) := by
  have t0 : 0 < t := by linarith
  refine higher_slope_spread (bend_curve hw t0) (power_curve t0) (bend_pow hw t0 2) (power_pow t0 2) fun s hs => ?_
  rw [div_lt_div_iff₀ (inner_pos hw.le hs) hs]; nlinarith

theorem spread_above_power {t w : ℝ} (t0 : 0 < t) (ht : t < 1) (hw : 0 < w) : spread (power t) < spread (bend w t) := by
  refine higher_slope_spread (power_curve t0) (bend_curve hw t0) (power_pow t0 2) (bend_pow hw t0 2) fun s hs => ?_
  rw [div_lt_div_iff₀ hs (inner_pos hw.le hs)]; nlinarith

/-- `W` strictly rises. -/
theorem spread_power_rises {t₁ t₂ : ℝ} (h1 : 0 < t₁) (h : t₁ < t₂) : spread (power t₁) < spread (power t₂) := by
  refine higher_slope_spread (power_curve h1) (power_curve (h1.trans h)) (power_pow h1 2) (power_pow (h1.trans h) 2) fun s hs => ?_
  rw [div_lt_div_iff_of_pos_right hs]; linarith

/-- With `w` held the spread rises with `t`. -/
theorem spread_bend_rises {w t₁ t₂ : ℝ} (hw : 0 < w) (h1 : 0 < t₁) (h : t₁ < t₂) : spread (bend w t₁) < spread (bend w t₂) := by
  refine higher_slope_spread (bend_curve hw h1) (bend_curve hw (h1.trans h)) (bend_pow hw h1 2) (bend_pow hw (h1.trans h) 2) fun s hs => ?_
  rw [div_lt_div_iff_of_pos_right (inner_pos hw.le hs)]; nlinarith

theorem spread_logRun_falls {w₁ w₂ : ℝ} (h1 : 0 < w₁) (h : w₁ < w₂) : spread (logRun w₂) < spread (logRun w₁) := by
  have h2 := h1.trans h
  refine higher_slope_spread (logRun_curve h2) (logRun_curve h1) (logRun_pow h2 2) (logRun_pow h1 2) fun s hs => ?_
  rw [div_lt_div_iff₀ (inner_pos h2.le hs) (inner_pos h1.le hs)]; nlinarith

/-! ## The skewness -/

/-- The difference of two log-slopes with one sign change at most. -/
lemma line_once {f : ℝ → ℝ} {A B : ℝ} {p : ℝ → ℝ} (hp : ∀ s, 0 < s → 0 < p s) (e : ∀ s, 0 < s → f s = (A + B * s) / p s) {σ : ℝ} : ¬TurnsFrom σ 3 f (Ioi 0) := fun h => by
  have h' : TurnsFrom σ 3 (fun s => A + B * s) (Ioi 0) := h.congr_sign fun s hs τ q => by
    rw [e s hs, ← mul_div_assoc] at q
    exact (div_pos_iff_of_pos_right (hp s hs)).mp q
  refine one_way_turns ?_ h'
  rcases le_total 0 B with q | q
  · exact Or.inl fun x _ y _ hxy => by have := mul_le_mul_of_nonneg_left hxy q; simp only; linarith
  · exact Or.inr fun x _ y _ hxy => by have := mul_le_mul_of_nonpos_left hxy q; simp only; linarith

lemma bend_goes_slow {w t p : ℝ} (hw : 0 < w) (hp : t < p) (p0 : 0 < p) : Tendsto (fun s => bend w t s / s ^ p) atTop (𝓝 0) := by
  have l1 : Tendsto (fun s : ℝ => s⁻¹ + w) atTop (𝓝 w) := by simpa using tendsto_inv_atTop_zero.add_const w
  have l2 : Tendsto (fun s : ℝ => s ^ (-(p - t))) atTop (𝓝 0) := tendsto_rpow_neg_atTop (by linarith)
  have l3 : Tendsto (fun s : ℝ => s ^ (-p)) atTop (𝓝 0) := tendsto_rpow_neg_atTop p0
  have l := ((l1.rpow_const (p := t) (Or.inl hw.ne')).mul l2).sub l3
  rw [mul_zero, sub_zero] at l
  refine l.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with s hs
  rw [bend, show 1 + w * s = (s⁻¹ + w) * s by field_simp, mul_rpow (by positivity) hs.le, neg_sub, rpow_sub hs, rpow_neg hs.le]
  have := (rpow_pos_of_pos hs p).ne'
  field_simp

lemma bend_fast {w t p : ℝ} (hw : 0 < w) (hp : p < t) (p0 : 0 < p) : Tendsto (fun s => bend w t s / s ^ p) atTop atTop := by
  have l1 : Tendsto (fun s : ℝ => s⁻¹ + w) atTop (𝓝 w) := by simpa using tendsto_inv_atTop_zero.add_const w
  have l2 : Tendsto (fun s : ℝ => s ^ (t - p)) atTop atTop := tendsto_rpow_atTop (by linarith)
  have l3 : Tendsto (fun s : ℝ => s ^ (-p)) atTop (𝓝 0) := tendsto_rpow_neg_atTop p0
  have l := ((l1.rpow_const (p := t) (Or.inl hw.ne')).pos_mul_atTop (rpow_pos_of_pos hw t) l2).atTop_add l3.neg
  refine l.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with s hs
  rw [bend, show 1 + w * s = (s⁻¹ + w) * s by field_simp, mul_rpow (by positivity) hs.le, rpow_sub hs, rpow_neg hs.le]
  have := (rpow_pos_of_pos hs p).ne'
  field_simp
  ring

/-- **With the mean and the standard deviation held the skewness strictly rises with `t`.** -/
theorem skew_bend_lt {w₁ w₂ t₁ t₂ : ℝ} (h1 : 0 < w₁) (h2 : 0 < w₂) (t1 : 0 < t₁) (h : t₁ < t₂) (e : spread (bend w₁ t₁) = spread (bend w₂ t₂)) :
    skewP (bend w₁ t₁) < skewP (bend w₂ t₂) := by
  have t2 := t1.trans h
  have c1 := bend_curve h1 t1
  have c2 := bend_curve h2 t2
  have i1 := bend_pow h1 t1 3
  have i2 := bend_pow h2 t2 3
  have v1 := sqrt_pos.mpr (rising_var c1.rising (bend_pow h1 t1 2))
  have v2 := sqrt_pos.mpr (rising_var c2.rising (bend_pow h2 t2 2))
  have p0 : 0 < (t₁ + t₂) / 2 := by linarith
  refine skew_by_turns c1.rising c2.rising i1 i2 (far_out c2.rising i2 p0 (bend_goes_slow h1 (by linarith) p0) (bend_fast h2 (by linarith) p0)) fun q => ?_
  have same : mom (bend w₁ t₁) 1 / √(mom (bend w₁ t₁) 2 - mom (bend w₁ t₁) 1 ^ 2) = mom (bend w₂ t₂) 1 / √(mom (bend w₂ t₂) 2 - mom (bend w₂ t₂) 1 ^ 2) := by
    have := congrArg Inv.inv e; rwa [spread, spread, inv_div, inv_div] at this
  have q' : TurnsFrom 1 (3 + 1) (fun s => (√(mom (bend w₁ t₁) 2 - mom (bend w₁ t₁) 1 ^ 2))⁻¹ * bend w₁ t₁ s - (√(mom (bend w₂ t₂) 2 - mom (bend w₂ t₂) 1 ^ 2))⁻¹ * bend w₂ t₂ s) (Ioi 0) :=
    q.congr_sign fun s _ τ r => by simp only [unit, same] at r; linarith
  have := (c1.times (inv_pos.mpr v1)).turns (c2.times (inv_pos.mpr v2)) q'
  refine line_once (A := (t₁ - 1) * w₁ - (t₂ - 1) * w₂) (B := ((t₁ - 1) - (t₂ - 1)) * (w₁ * w₂)) (p := fun s => (1 + w₁ * s) * (1 + w₂ * s))
    (fun s hs => mul_pos (inner_pos h1.le hs) (inner_pos h2.le hs)) (fun s hs => ?_) this
  have a := (inner_pos h1.le hs).ne'
  have b := (inner_pos h2.le hs).ne'
  field_simp
  ring

/-- **`K` strictly rises.** -/
theorem skew_power_lt {t₁ t₂ : ℝ} (t1 : 0 < t₁) (h : t₁ < t₂) : skewP (power t₁) < skewP (power t₂) := by
  have t2 := t1.trans h
  have c1 := power_curve t1
  have c2 := power_curve t2
  have i1 := power_pow t1 3
  have i2 := power_pow t2 3
  have v1 := sqrt_pos.mpr (rising_var c1.rising (power_pow t1 2))
  have v2 := sqrt_pos.mpr (rising_var c2.rising (power_pow t2 2))
  have p0 : 0 < (t₁ + t₂) / 2 := by linarith
  have l1 : Tendsto (fun s : ℝ => power t₁ s / s ^ ((t₁ + t₂) / 2)) atTop (𝓝 0) := by
    refine (tendsto_rpow_neg_atTop (show 0 < (t₁ + t₂) / 2 - t₁ by linarith)).congr' ?_
    filter_upwards [eventually_gt_atTop 0] with s hs
    rw [power, neg_sub, rpow_sub hs]
  have l2 : Tendsto (fun s : ℝ => power t₂ s / s ^ ((t₁ + t₂) / 2)) atTop atTop := by
    refine (tendsto_rpow_atTop (show 0 < t₂ - (t₁ + t₂) / 2 by linarith)).congr' ?_
    filter_upwards [eventually_gt_atTop 0] with s hs
    rw [power, rpow_sub hs]
  refine skew_by_turns c1.rising c2.rising i1 i2 (far_out c2.rising i2 p0 l1 l2) fun q => ?_
  obtain ⟨q₁, q₂, H⟩ := (c1.times (inv_pos.mpr v1)).sub_slopes (c2.times (inv_pos.mpr v2))
  have H' : Slopes (unit (power t₁)) (unit (power t₂)) q₁ q₂ fun s => (t₁ - 1) / s - (t₂ - 1) / s :=
    ⟨fun s hs => (H.d1 s hs).const_add _, fun s hs => (H.d2 s hs).const_add _, H.p1, H.p2, H.ratio⟩
  obtain ⟨z, -, hz⟩ := slopes_plain (k := 2) H' q
  have a := hz 0 (by norm_num)
  have s0 : 0 < z 0 := a.1
  have a : 0 < 1 * (-1) ^ 0 * ((t₁ - 1) / z 0 - (t₂ - 1) / z 0) := a.2
  rw [← sub_div, pow_zero, mul_one, one_mul, div_pos_iff_of_pos_right s0] at a
  linarith

end Surpyval.MeasureOffsetMomentsCurves

#print axioms Surpyval.MeasureOffsetMomentsCurves.higher_slope_spread
#print axioms Surpyval.MeasureOffsetMomentsCurves.skew_bend_lt
#print axioms Surpyval.MeasureOffsetMomentsCurves.skew_power_lt
