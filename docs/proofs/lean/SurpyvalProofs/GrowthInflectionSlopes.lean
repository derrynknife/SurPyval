import SurpyvalProofs.GrowthInflectionCeiling
import SurpyvalProofs.GrowthInflectionWays

/-!
# `InflectionS`: the slopes of `P` in `β` and in `q = 1 / ψ`

For Theorems 9a and 12 of `docs/proofs/growth.rst` and the bounds after Theorem 12.

* `early_slope`: the slope of `P` in `β` at a fixed `σ` (`τ` here), from `β = 0` on, where it is a slope to the right.
* `growth_slope_falls`: the slope of `log y` in `β` falls with `β` and with `σ`, and that of `log S` with `β`.
* `rise_slope`: the slope of `P` in `q` for the rate `e^(b t) / (1 + q e^(b t)) ^ 2`, from `q = 0` on, where it is the exponentially rising rate; `growth_part_monotone`: its parts rise with `b` and fall with `q`.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthInflectionSlopes

open GrowthRates GrowthInflectionCurve GrowthInflectionModel GrowthInflectionCeiling

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {D : History ι κ σ}

/-- What each stretch expects, up to the scale. -/
noncomputable def expd (ln kn sp : ℝ → ℝ) (a e : ℝ) : ℝ := exp (ln a + sp (e - a) - kn a - kn e)

/-- The slope of `P` from those of its parts. -/
noncomputable def chartS (D : History ι κ σ) (ln kn sp kn' sp' : ℝ → ℝ) : ℝ :=
  ∑ i, D.w i * -(2 * kn' (D.x i)) + ∑ k, D.n k * (sp' (D.r k - D.l k) - kn' (D.l k) - kn' (D.r k)) + D.N * ((∑ j, expd ln kn sp (D.a j) (D.e j) * (kn' (D.a j) + kn' (D.e j) - sp' (D.e j - D.a j))) / ∑ j, expd ln kn sp (D.a j) (D.e j))

lemma chart_slope [Nonempty σ] {ln : ℝ → ℝ} {kn sp : ℝ → ℝ → ℝ} {kn' sp' : ℝ → ℝ} {S : Set ℝ} {z : ℝ} (hx : ∀ i, HasDerivWithinAt (fun z => kn z (D.x i)) (kn' (D.x i)) S z)
    (hl : ∀ k, HasDerivWithinAt (fun z => kn z (D.l k)) (kn' (D.l k)) S z) (hr : ∀ k, HasDerivWithinAt (fun z => kn z (D.r k)) (kn' (D.r k)) S z) (ha : ∀ j, HasDerivWithinAt (fun z => kn z (D.a j)) (kn' (D.a j)) S z) (he : ∀ j, HasDerivWithinAt (fun z => kn z (D.e j)) (kn' (D.e j)) S z)
    (hk : ∀ k, HasDerivWithinAt (fun z => sp z (D.r k - D.l k)) (sp' (D.r k - D.l k)) S z) (hj : ∀ j, HasDerivWithinAt (fun z => sp z (D.e j - D.a j)) (sp' (D.e j - D.a j)) S z) :
    HasDerivWithinAt (fun z => chartP D ln (kn z) (sp z)) (chartS D ln (kn z) (sp z) kn' sp') S z := by
  have W : 0 < ∑ j, expd ln (kn z) (sp z) (D.a j) (D.e j) := Finset.sum_pos (fun j _ => exp_pos _) Finset.univ_nonempty
  have d1 := HasDerivWithinAt.fun_sum (u := Finset.univ) fun i _ => (((hx i).const_mul 2).const_sub (ln (D.x i))).const_mul (D.w i)
  have d2 := HasDerivWithinAt.fun_sum (u := Finset.univ) fun k _ => ((((hk k).const_add (ln (D.l k))).sub (hl k)).sub (hr k)).const_mul (D.n k)
  have d3 := HasDerivWithinAt.fun_sum (u := Finset.univ) fun j _ => ((((hj j).const_add (ln (D.a j))).sub (ha j)).sub (he j)).exp
  have d := (d1.add d2).sub ((d3.log W.ne').const_mul D.N)
  refine d.congr_deriv ?_
  unfold chartS
  have : ∑ j, exp (ln (D.a j) + sp z (D.e j - D.a j) - kn z (D.a j) - kn z (D.e j)) * (sp' (D.e j - D.a j) - kn' (D.a j) - kn' (D.e j)) = -∑ j, expd ln (kn z) (sp z) (D.a j) (D.e j) * (kn' (D.a j) + kn' (D.e j) - sp' (D.e j - D.a j)) := by
    rw [← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun j _ => by unfold expd; ring
  simp only [Pi.sub_apply, Pi.add_apply] at *
  rw [this]; unfold expd; ring

/-! ## In `β` -/

/-- The slope of `S` in `β`, at `β = 0` too. -/
noncomputable def ssC (β u : ℝ) : ℝ := ∫ v in (0:ℝ)..u, v * ss β v / 2

lemma ss_cont2 : Continuous fun p : ℝ × ℝ => ss p.1 p.2 := by
  have : Continuous (Function.uncurry fun (p : ℝ × ℝ) (y : ℝ) => cosh (√p.1 * y)) := by unfold Function.uncurry; fun_prop
  exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous this continuous_snd

attribute [local irreducible] ss

lemma ssC_cont2 : Continuous fun p : ℝ × ℝ => ssC p.1 p.2 := by
  have a : Continuous fun q : (ℝ × ℝ) × ℝ => ss q.1.1 q.2 := ss_cont2.comp ((continuous_fst.comp continuous_fst).prodMk continuous_snd)
  have b : Continuous fun q : (ℝ × ℝ) × ℝ => q.2 * ss q.1.1 q.2 / 2 := (continuous_snd.mul a).div_const 2
  exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous (f := fun (p : ℝ × ℝ) (y : ℝ) => y * ss p.1 y / 2) (s := fun p : ℝ × ℝ => p.2) b continuous_snd

lemma ssC_eq {β : ℝ} (hβ : 0 < β) (u : ℝ) : ssB β u = ssC β u := by
  have c : Continuous fun v => v * ss β v / 2 := (continuous_id.mul (ss_cont2.comp (continuous_const.prodMk continuous_id))).div_const 2
  have d : ∀ v ∈ uIcc 0 u, HasDerivAt (ssB β) (v * ss β v / 2) v := fun v _ => by
    refine ((((hasDerivAt_id v).mul (cc_slope hβ.le v)).sub (ss_slope β v)).div_const (2 * β)).congr_deriv ?_
    simp only [id]; field_simp; ring
  unfold ssC
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt d (c.intervalIntegrable _ _)]
  simp [ssB, ss_zero]

lemma ssC_flat (u : ℝ) : ssC 0 u = u ^ 3 / 6 := by
  unfold ssC
  rw [intervalIntegral.integral_congr (g := fun v => v ^ 2 / 2) fun v _ => by simp only [ss_flat]; ring]
  rw [intervalIntegral.integral_div, integral_pow]; norm_num; ring

lemma ssC_nonneg {β u : ℝ} (hu : 0 ≤ u) : 0 ≤ ssC β u :=
  intervalIntegral.integral_nonneg hu fun v hv => div_nonneg (mul_nonneg hv.1 (ss_nonneg β hv.1)) two_pos.le

lemma ss_within {β : ℝ} (hβ : 0 ≤ β) (u : ℝ) : HasDerivWithinAt (fun β => ss β u) (ssC β u) (Ici β) β := by
  rcases hβ.eq_or_lt with rfl | h
  · refine hasDerivWithinAt_Ici_of_tendsto_deriv (s := Ioi 0) (fun b hb => (ss_by hb u).differentiableAt.differentiableWithinAt) (ss_cont2.comp (continuous_id.prodMk continuous_const)).continuousWithinAt self_mem_nhdsWithin ?_
    have t : Tendsto (fun b => ssC b u) (𝓝[>] 0) (𝓝 (ssC 0 u)) := ((ssC_cont2.comp (continuous_id.prodMk continuous_const)).tendsto 0).mono_left nhdsWithin_le_nhds
    refine t.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with b hb
    rw [(ss_by hb u).deriv, ssC_eq hb]
  · rw [← ssC_eq h]; exact (ss_by h u).hasDerivWithinAt

lemma cc_within {β : ℝ} (hβ : 0 ≤ β) (u : ℝ) : HasDerivWithinAt (fun β => cc β u) (u * ss β u / 2) (Ici β) β := by
  rcases hβ.eq_or_lt with rfl | h
  · refine hasDerivWithinAt_Ici_of_tendsto_deriv (s := Ioi 0) (fun b hb => (cc_by hb u).differentiableAt.differentiableWithinAt) (by unfold cc; exact Continuous.continuousWithinAt (by fun_prop)) self_mem_nhdsWithin ?_
    have t : Tendsto (fun b => u * ss b u / 2) (𝓝[>] 0) (𝓝 (u * ss 0 u / 2)) := ((((ss_cont2.comp (continuous_id.prodMk continuous_const)).tendsto 0).const_mul u).div_const 2).mono_left nhdsWithin_le_nhds
    refine t.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with b hb using (cc_by hb u).deriv.symm
  · exact (cc_by h u).hasDerivWithinAt

/-- The slope of `log y` in `β`, at `β = 0` too. -/
noncomputable def ySl (β τ u : ℝ) : ℝ := (u * ss β u / 2 + τ * ssC β u) / yy β τ u
/-- The slope of `log S`. -/
noncomputable def sSl (β u : ℝ) : ℝ := ssC β u / ss β u

lemma ySl_eq {β : ℝ} (hβ : 0 < β) (τ u : ℝ) : ySl β τ u = yB (β, τ) u := by unfold ySl yB; rw [ssC_eq hβ]
lemma sSl_eq {β : ℝ} (hβ : 0 < β) (u : ℝ) : sSl β u = sB β u := by unfold sSl sB; rw [ssC_eq hβ]

/-- `G(t)` of Theorem 9a, and `t ^ 2 / 6`. -/
lemma ySl_flat {τ u : ℝ} (hτ : 0 ≤ τ) (hu : 0 ≤ u) : ySl 0 τ u = u ^ 2 * (3 + τ * u) / (6 * (1 + τ * u)) := by
  have : 0 < 1 + τ * u := by positivity
  unfold ySl yy; rw [ss_flat, ssC_flat, cc_flat]; field_simp; ring

lemma sSl_flat (u : ℝ) : sSl 0 u = u ^ 2 / 6 := by
  unfold sSl; rw [ss_flat, ssC_flat]
  rcases eq_or_ne u 0 with rfl | h
  · simp
  · field_simp

lemma y_within {β τ u : ℝ} (hβ : 0 ≤ β) (hτ : 0 ≤ τ) (hu : 0 ≤ u) : HasDerivWithinAt (fun β => log (yy β τ u)) (ySl β τ u) (Ici β) β :=
  ((cc_within hβ u).add ((ss_within hβ u).const_mul τ)).log (yy_pos hτ hu).ne'

lemma s_within {β u : ℝ} (hβ : 0 ≤ β) (hu : 0 < u) : HasDerivWithinAt (fun β => log (ss β u)) (sSl β u) (Ici β) β := (ss_within hβ u).log (ss_pos β hu).ne'

/-- The slope of `P` in `β`, to the right. -/
noncomputable def earlyS (D : History ι κ σ) (s β τ : ℝ) : ℝ := chartS D (fun _ => 0) (fun t => log (yy β τ (t - s))) (fun w => log (ss β w)) (fun t => ySl β τ (t - s)) fun w => sSl β w

lemma early_slope (h : D.Legal) {s β τ : ℝ} (hs : From D s) (hβ : 0 ≤ β) (hτ : 0 ≤ τ) : HasDerivWithinAt (fun β => earlyP D s β τ) (earlyS D s β τ) (Ici β) β := by
  have := some_stretch h
  have y : ∀ t, s ≤ t → HasDerivWithinAt (fun β => log (yy β τ (t - s))) (ySl β τ (t - s)) (Ici β) β := fun t ht => y_within hβ hτ (sub_nonneg.2 ht)
  exact chart_slope (ln := fun _ => 0) (kn := fun β t => log (yy β τ (t - s))) (sp := fun β w => log (ss β w)) (kn' := fun t => ySl β τ (t - s)) (sp' := fun w => sSl β w)
    (fun i => y _ (from_x h hs i)) (fun k => y _ (from_l h hs k)) (fun k => y _ ((from_l h hs k).trans (h.l_lt k).le)) (fun j => y _ (hs.2 j)) (fun j => y _ ((hs.2 j).trans (h.a_lt j).le))
    (fun k => s_within hβ (sub_pos.2 (h.l_lt k))) fun j => s_within hβ (sub_pos.2 (h.a_lt j))

/-- At `β > 0` it is the slope on both sides. -/
lemma early_slope_in (h : D.Legal) {s β τ : ℝ} (hs : From D s) (hβ : 0 < β) (hτ : 0 ≤ τ) : HasDerivAt (fun β => earlyP D s β τ) (earlyS D s β τ) β := by
  have := some_stretch h
  rw [← hasDerivWithinAt_univ]
  have y : ∀ t, s ≤ t → HasDerivWithinAt (fun β => log (yy β τ (t - s))) (ySl β τ (t - s)) univ β := fun t ht => by
    rw [hasDerivWithinAt_univ, ySl_eq hβ]
    have := ((cc_by hβ (t - s)).add ((ss_by hβ (t - s)).const_mul τ)).log (yy_pos (β := β) hτ (sub_nonneg.2 ht)).ne'
    exact this
  have S : ∀ w, 0 < w → HasDerivWithinAt (fun β => log (ss β w)) (sSl β w) univ β := fun w hw => by
    rw [hasDerivWithinAt_univ, sSl_eq hβ]; exact (ss_by hβ w).log (ss_pos β hw).ne'
  exact chart_slope (ln := fun _ => 0) (kn := fun β t => log (yy β τ (t - s))) (sp := fun β w => log (ss β w)) (kn' := fun t => ySl β τ (t - s)) (sp' := fun w => sSl β w)
    (fun i => y _ (from_x h hs i)) (fun k => y _ (from_l h hs k)) (fun k => y _ ((from_l h hs k).trans (h.l_lt k).le)) (fun j => y _ (hs.2 j)) (fun j => y _ ((hs.2 j).trans (h.a_lt j).le))
    (fun k => S _ (sub_pos.2 (h.l_lt k))) fun j => S _ (sub_pos.2 (h.a_lt j))

/-- The slope to the right of a concave function falls. -/
lemma right_slope_falls {f f' : ℝ → ℝ} (hf : ConcaveOn ℝ (Ici 0) f) (hd : ∀ b, 0 ≤ b → HasDerivWithinAt f (f' b) (Ici b) b) {b c : ℝ} (hb : 0 ≤ b) (hbc : b ≤ c) : f' c ≤ f' b := by
  rcases hbc.eq_or_lt with rfl | l
  · exact le_rfl
  have hc := hb.trans hbc
  have t1 : Tendsto (slope f b) (𝓝[>] b) (𝓝 (f' b)) := (hasDerivWithinAt_iff_tendsto_slope' self_notMem_Ioi).1 ((hd b hb).mono Ioi_subset_Ici_self)
  have t2 : Tendsto (slope f c) (𝓝[>] c) (𝓝 (f' c)) := (hasDerivWithinAt_iff_tendsto_slope' self_notMem_Ioi).1 ((hd c hc).mono Ioi_subset_Ici_self)
  refine le_trans (b := slope f b c) (le_of_tendsto t2 ?_) (ge_of_tendsto t1 ?_)
  · filter_upwards [self_mem_nhdsWithin] with x hx
    have hx : c < x := hx
    rw [slope_comm f b c]
    exact hf.slope_anti hc ⟨hb, l.ne⟩ ⟨hc.trans hx.le, hx.ne'⟩ (hbc.trans hx.le)
  · filter_upwards [Ioo_mem_nhdsGT l] with x hx
    exact hf.slope_anti hb ⟨hb.trans hx.1.le, hx.1.ne'⟩ ⟨hc, l.ne'⟩ hx.2.le

/-- After Theorem 12 of growth.rst: the slope of `log y` in `β` falls with `β` and with `σ`, and the slope of `log S` with `β`. -/
theorem growth_slope_falls {u : ℝ} (hu : 0 ≤ u) : (∀ {β β' τ}, 0 ≤ β → β ≤ β' → 0 ≤ τ → ySl β' τ u ≤ ySl β τ u) ∧ (∀ {β τ τ'}, 0 ≤ β → 0 ≤ τ → τ ≤ τ' → ySl β τ' u ≤ ySl β τ u) ∧ (0 < u → ∀ {β β'}, 0 ≤ β → β ≤ β' → sSl β' u ≤ sSl β u) := by
  refine ⟨fun {β β' τ} hβ hb hτ => ?_, fun {β τ τ'} hβ hτ hb => ?_, fun hu' {β β'} hβ hb => ?_⟩
  · refine right_slope_falls (f := fun β => log (yy β τ u)) (f' := fun β => ySl β τ u) ⟨convex_Ici 0, fun x hx y hy p q hp hq hpq => ?_⟩ (fun b hb => y_within hb hτ hu) hβ hb
    have := (growth_curve_concave hu).2 (show ((x, τ) : ℝ × ℝ) ∈ Ici (0:ℝ) ×ˢ Ici (0:ℝ) from ⟨hx, hτ⟩) (show ((y, τ) : ℝ × ℝ) ∈ Ici (0:ℝ) ×ˢ Ici (0:ℝ) from ⟨hy, hτ⟩) hp hq hpq
    simp only [smul_eq_mul, Prod.smul_mk, Prod.mk_add_mk] at this ⊢
    rwa [show p * τ + q * τ = τ by rw [← add_mul, hpq, one_mul]] at this
  · have hτ' := hτ.trans hb
    have y1 := yy_pos (β := β) hτ hu
    have y2 := yy_pos (β := β) hτ' hu
    -- `S_β C ≤ u S ^ 2 / 2`
    have key : ssC β u * cc β u ≤ u * ss β u / 2 * ss β u := by
      rcases hβ.eq_or_lt with rfl | h
      · rw [ssC_flat, cc_flat, ss_flat]; have := pow_nonneg hu 3; nlinarith
      · rw [← ssC_eq h]; unfold ssB
        rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
        have sq := square hβ u
        have a := mul_le_mul_of_nonneg_left (one_le_cc β u) (ss_nonneg β hu)
        have b := le_ss β hu
        have e : u * ss β u / 2 * ss β u * (2 * β) = u * (cc β u ^ 2 - 1) := by linear_combination -u * sq
        rw [e]; nlinarith
    unfold ySl
    rw [div_le_div_iff₀ y2 y1]
    unfold yy
    have := mul_le_mul_of_nonneg_left key (sub_nonneg.2 hb)
    linear_combination this
  · exact right_slope_falls (f := fun β => log (ss β u)) (f' := fun β => sSl β u) (growth_swing_concave hu') (fun b hb => s_within hb hu') hβ hb

/-! ## In `q = 1 / ψ` -/

/-- The rate of the late chart in `q = e^(-m)`; at `q = 0` the exponentially rising rate. -/
noncomputable def rise (b q t : ℝ) : ℝ := exp (b * t) / (1 + q * exp (b * t)) ^ 2
/-- The slope of `log (1 + q e^(b t))` in `q`. -/
noncomputable def tt (b q t : ℝ) : ℝ := exp (b * t) / (1 + q * exp (b * t))

lemma rise_den {q : ℝ} (hq : 0 ≤ q) (b t : ℝ) : 0 < 1 + q * exp (b * t) := by have := mul_nonneg hq (exp_pos (b * t)).le; linarith

/-- `P` for that rate, by its parts. -/
noncomputable def riseP (D : History ι κ σ) (b q : ℝ) : ℝ := chartP D (fun t => b * t) (fun t => log (1 + q * exp (b * t))) fun w => log (ee b w)
noncomputable def riseS (D : History ι κ σ) (b q : ℝ) : ℝ := chartS D (fun t => b * t) (fun t => log (1 + q * exp (b * t))) (fun w => log (ee b w)) (tt b q) fun _ => 0

/-- What the rate expects. -/
lemma rise_int {b q : ℝ} (hq : 0 ≤ q) {l r : ℝ} (hr : l < r) : ∫ t in l..r, rise b q t = exp (b * l + log (ee b (r - l)) - log (1 + q * exp (b * l)) - log (1 + q * exp (b * r))) := by
  have p := rise_den hq b
  have c : Continuous (rise b q) := by
    have c1 : Continuous fun t => exp (b * t) := by fun_prop
    have c2 : Continuous fun t => (1 + q * exp (b * t)) ^ 2 := by fun_prop
    exact c1.div c2 fun t => (pow_pos (p t) 2).ne'
  have e0 : ee b (l - l) = 0 := by simp [ee]
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun t => exp (b * l) * ee b (t - l) / (1 + q * exp (b * t)) / (1 + q * exp (b * l))) (fun t _ => ?_) (c.intervalIntegrable _ _)]
  · rw [e0, exp_sub, exp_sub, exp_add, exp_log (ee_pos b (sub_pos.2 hr)), exp_log (p l), exp_log (p r)]
    have := (p l).ne'; have := (p r).ne'; field_simp; ring
  · have d1 : HasDerivAt (fun t => ee b (t - l)) (exp (b * (t - l))) t := by simpa using (ee_slope b (t - l)).comp_sub_const t l
    have d2 : HasDerivAt (fun t => 1 + q * exp (b * t)) (q * (exp (b * t) * b)) t := by simpa using ((((hasDerivAt_id t).const_mul b).exp).const_mul q).const_add 1
    refine (((d1.const_mul (exp (b * l))).div d2 (p t).ne').div_const _).congr_deriv ?_
    have e1 : exp (b * l) * exp (b * (t - l)) = exp (b * t) := by rw [← exp_add]; ring_nf
    have e2 : exp (b * l) * (b * ee b (t - l)) = exp (b * t) - exp (b * l) := by rw [ee_mul, mul_sub, e1, mul_one]
    unfold rise
    have h1 := (p t).ne'
    have h2 := (p l).ne'
    rw [div_div, div_eq_div_iff (by positivity) (by positivity)]
    linear_combination (1 + q * exp (b * t)) ^ 3 * e1 - q * exp (b * t) * (1 + q * exp (b * t)) ^ 2 * e2

lemma rise_profile (h : D.Legal) (b : ℝ) {q : ℝ} (hq : 0 ≤ q) : D.Finite (rise b q) ∧ profile D (rise b q) = riseP D b q := by
  have := some_stretch h
  refine chart_profile (fun i => ?_) (fun k => rise_int hq (h.l_lt k)) fun j => rise_int hq (h.a_lt j)
  have p := rise_den hq b (D.x i)
  unfold rise
  rw [exp_sub, show 2 * log (1 + q * exp (b * D.x i)) = log ((1 + q * exp (b * D.x i)) ^ 2) by rw [log_pow]; norm_num, exp_log (by positivity)]

lemma rise_flat (b : ℝ) : rise b 0 = fun t => exp (b * t) := by funext t; simp [rise]

lemma rise_infl {b ψ : ℝ} (hψ : 0 < ψ) (t : ℝ) : infl b ψ t = b * (1 + ψ) / ψ ^ 2 * rise b (1 / ψ) t := by
  unfold infl rise
  rw [exp_neg]
  have := exp_pos (b * t)
  field_simp; ring

lemma rise_slope (h : D.Legal) (b : ℝ) {q : ℝ} (hq : 0 ≤ q) : HasDerivAt (fun q => riseP D b q) (riseS D b q) q := by
  have := some_stretch h
  rw [← hasDerivWithinAt_univ]
  have y : ∀ t, HasDerivWithinAt (fun q => log (1 + q * exp (b * t))) (tt b q t) univ q := fun t => by
    rw [hasDerivWithinAt_univ]
    have d : HasDerivAt (fun q => 1 + q * exp (b * t)) (exp (b * t)) q := by simpa using ((hasDerivAt_id q).mul_const (exp (b * t))).const_add 1
    exact d.log (rise_den hq b t).ne'
  exact chart_slope (ln := fun t => b * t) (kn := fun q t => log (1 + q * exp (b * t))) (sp := fun _ w => log (ee b w)) (kn' := tt b q) (sp' := fun _ => 0)
    (fun i => y _) (fun k => y _) (fun k => y _) (fun j => y _) (fun j => y _) (fun k => hasDerivWithinAt_const _ _ _) fun j => hasDerivWithinAt_const _ _ _

/-- After Theorem 12 of growth.rst: `e^(b t) / (1 + q e^(b t))` rises with `b` and falls with `q`. -/
theorem growth_part_monotone {t : ℝ} (ht : 0 ≤ t) : (∀ {b b' q}, 0 ≤ q → b ≤ b' → tt b q t ≤ tt b' q t) ∧ ∀ {b q q'}, 0 ≤ q → q ≤ q' → tt b q' t ≤ tt b q t := by
  constructor
  · intro b b' q hq hb
    have e : exp (b * t) ≤ exp (b' * t) := exp_le_exp.2 (mul_le_mul_of_nonneg_right hb ht)
    unfold tt; rw [div_le_div_iff₀ (rise_den hq b t) (rise_den hq b' t)]; linarith
  · intro b q q' hq hqq
    have p := exp_pos (b * t)
    exact div_le_div_of_nonneg_left p.le (rise_den hq b t) (by have := mul_le_mul_of_nonneg_right hqq p.le; linarith)

end Surpyval.GrowthInflectionSlopes

#print axioms Surpyval.GrowthInflectionSlopes.growth_slope_falls
#print axioms Surpyval.GrowthInflectionSlopes.growth_part_monotone
