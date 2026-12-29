import SurpyvalProofs.GrowthInflectionSlopes

/-!
# `InflectionS`: when there is no best curve, and what a cover shows

Theorem 12 of `docs/proofs/growth.rst` (`growth_no_best`), and the bounds with which the package sees over a cell that a slope is below 0 (`growth_early_falls`, `growth_rise_falls`). The page gives those of the parts; that of the shares that several stretches have in what is expected is here too. In `β` the shares are bounded by planes above and below. In `q` the package divides the greatest that each stretch can expect by the least at the cell's lowest `b`, which is not the least over the cell; the sum it makes with that is a bound all the same, as `Σ_j ∫ T r ≤ (∫ e^(2 h t) / ∫ e^(h t)) ∫ r` (`later_share`).

`growth_best_from_cover` is what is left of Theorem 9 once the ceilings where no curve of the model is are below a curve.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthInflectionNone

open GrowthRates GrowthInflectionCurve GrowthInflectionModel GrowthInflectionBeyond GrowthInflectionLimits GrowthInflectionWays GrowthInflectionSlopes

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {D : History ι κ σ}

/-! ## Theorem 12 -/

lemma higher_left {f : ℝ → ℝ} {d x : ℝ} (h : HasDerivAt f d x) (hd : d < 0) : ∀ᶠ y in 𝓝[<] x, f x < f y := by
  have t := (hasDerivAt_iff_tendsto_slope.1 h).mono_left (nhdsWithin_mono x (show Iio x ⊆ {x}ᶜ from fun y hy => (ne_of_lt hy : y ≠ x)))
  filter_upwards [t.eventually (gt_mem_nhds hd), self_mem_nhdsWithin] with y hy hx
  have hx : y < x := hx
  rw [slope_def_field, div_neg_iff] at hy
  rcases hy with ⟨a, -⟩ | ⟨-, b⟩ <;> linarith

lemma early_model (h : D.Legal) {s β τ : ℝ} (hs : From D s) (hβ : 0 < β) (hτ : 0 ≤ τ) (he : τ * ss β s < cc β s) : ∃ p ∈ Shapes, profile D (infl p.1 p.2) = earlyP D s β τ := by
  obtain ⟨ψ, hψ, c, hc, e⟩ := growth_early_curve hβ hτ hs.1 he
  have hb : 0 < 2 * √β := by have := sqrt_pos.2 hβ; positivity
  refine ⟨(2 * √β, ψ), ⟨hb, hψ⟩, ?_⟩
  rw [← (early_profile h hs hβ.le hτ).2]
  exact (profile_of h hs hc e (infl_finite h hb hψ).1).2.symm

lemma rise_model (h : D.Legal) {b q : ℝ} (hb : 0 < b) (hq : 0 < q) : (b, 1 / q) ∈ Shapes ∧ profile D (infl b (1 / q)) = riseP D b q := by
  have p : 0 < 1 / q := one_div_pos.2 hq
  have m : (b, 1 / q) ∈ Shapes := ⟨hb, by show -1 < 1 / q; linarith⟩
  refine ⟨m, ?_⟩
  rw [← (rise_profile h b hq.le).2]
  have c : 0 < b * (1 + 1 / q) / (1 / q) ^ 2 := by positivity
  refine (profile_of h (s := 0) ⟨le_rfl, h.a_nonneg⟩ c (fun t _ => ?_) (rise_profile h b hq.le).1).2
  have := rise_infl (b := b) p t; rwa [one_div_one_div] at this

/-- The curve `(b, ψ)` is at the place `(β, τ)` of the early chart, `β > 0`, and the slope of `P` in `β` is below 0 there. -/
def FallsBeta (D : History ι κ σ) (s b ψ : ℝ) : Prop := ∃ β τ, 0 < β ∧ 0 ≤ τ ∧ τ * ss β s < cc β s ∧ (∃ c, 0 < c ∧ ∀ t, s ≤ t → infl b ψ t = c * early s β τ t) ∧ earlyS D s β τ < 0

/-- `ψ > 0`, and the slope of `P` in `q = 1 / ψ` at this `b` is below 0. -/
def FallsQ (D : History ι κ σ) (b ψ : ℝ) : Prop := 0 < ψ ∧ riseS D b (1 / ψ) < 0

/-- **Theorem 12** of growth.rst. `L` is the greatest `P` at `β = 0` and of the exponentially rising rates, or no more than the least number above them. If at every curve of the model `P < L`, or the slope in `β` is below 0, or that in `q`, there is no best fit. -/
theorem growth_no_best (h : D.Legal) {s : ℝ} (hs : From D s) {L : ℝ} (hL : ∀ c < L, (∃ τ, 0 ≤ τ ∧ τ * s < 1 ∧ c < profile D fun t => 1 / (1 + τ * (t - s)) ^ 2) ∨ ∃ b, 0 < b ∧ c < profile D fun t => exp (b * t))
    (cover : ∀ b ψ, (b, ψ) ∈ Shapes → profile D (infl b ψ) < L ∨ FallsBeta D s b ψ ∨ FallsQ D b ψ) : ¬ ∃ a b ψ, BestInflection D a b ψ := by
  rintro ⟨a, b, ψ, hb⟩
  obtain ⟨hm, -, top⟩ := (inflection_best_iff h).1 hb
  have contra : ∀ p ∈ Shapes, ¬ profile D (infl b ψ) < profile D (infl p.1 p.2) := fun p hp => not_lt.2 (top p hp)
  rcases cover b ψ hm with l | ⟨β, τ, hβ, hτ, he, ⟨c, hc, e⟩, fall⟩ | ⟨hψ, fall⟩
  · rcases hL _ l with ⟨τ, hτ, hτs, g⟩ | ⟨b', hb', g⟩
    · have E : (fun t => 1 / (1 + τ * (t - s)) ^ 2) = early s 0 τ := by funext t; unfold early yy; rw [cc_flat, ss_flat]
      rw [E, (early_profile h hs le_rfl hτ).2] at g
      have c1 : Tendsto (fun β => earlyP D s β τ) (𝓝[>] 0) (𝓝 (earlyP D s 0 τ)) := (early_slope h hs le_rfl hτ).continuousWithinAt.tendsto.mono_left (nhdsWithin_mono _ Ioi_subset_Ici_self)
      have c2 : Tendsto (fun β => cc β s - τ * ss β s) (𝓝[>] 0) (𝓝 (cc 0 s - τ * ss 0 s)) :=
        ((cc_within le_rfl s).continuousWithinAt.sub ((ss_within le_rfl s).continuousWithinAt.const_mul τ)).tendsto.mono_left (nhdsWithin_mono _ Ioi_subset_Ici_self)
      rw [cc_flat, ss_flat] at c2
      obtain ⟨β, h1, h2, h3⟩ := ((c1.eventually (lt_mem_nhds g)).and ((c2.eventually (lt_mem_nhds (sub_pos.2 hτs))).and self_mem_nhdsWithin)).exists
      obtain ⟨p, hp, ep⟩ := early_model h hs h3 hτ (sub_pos.1 h2)
      exact contra p hp (by rw [ep]; exact h1)
    · rw [← rise_flat, (rise_profile h b' le_rfl).2] at g
      have c1 : Tendsto (fun q => riseP D b' q) (𝓝[>] 0) (𝓝 (riseP D b' 0)) := (rise_slope h b' le_rfl).continuousAt.tendsto.mono_left nhdsWithin_le_nhds
      obtain ⟨q, h1, h2⟩ := ((c1.eventually (lt_mem_nhds g)).and self_mem_nhdsWithin).exists
      obtain ⟨m, e⟩ := rise_model h hb' h2
      exact contra _ m (by rw [e]; exact h1)
  · have eP : profile D (infl b ψ) = earlyP D s β τ := by
      rw [← (early_profile h hs hβ.le hτ).2]; exact (profile_of h hs hc e (early_profile h hs hβ.le hτ).1).2
    have c2 : Tendsto (fun β => cc β s - τ * ss β s) (𝓝[<] β) (𝓝 (cc β s - τ * ss β s)) :=
      (((GrowthInflectionCeiling.cc_by hβ s).continuousAt.sub ((GrowthInflectionCeiling.ss_by hβ s).continuousAt.const_mul τ)).tendsto).mono_left nhdsWithin_le_nhds
    obtain ⟨β', h1, h2, h3⟩ := ((higher_left (early_slope_in h hs hβ hτ) fall).and ((c2.eventually (lt_mem_nhds (sub_pos.2 he))).and (nhdsWithin_le_nhds (lt_mem_nhds hβ)))).exists
    obtain ⟨p, hp, ep⟩ := early_model h hs h3 hτ (sub_pos.1 h2)
    exact contra p hp (by rw [ep, eP]; exact h1)
  · have hq : 0 < 1 / ψ := one_div_pos.2 hψ
    obtain ⟨-, eP⟩ := rise_model h hm.1 hq
    rw [one_div_one_div] at eP
    obtain ⟨q, h1, h2⟩ := ((higher_left (rise_slope h b hq.le) fall).and (nhdsWithin_le_nhds (lt_mem_nhds hq))).exists
    obtain ⟨m, e⟩ := rise_model h hm.1 h2
    exact contra _ m (by rw [e, eP]; exact h1)

/-! ## A best curve from a cover -/

/-- If all curves outside a compact part of the model are no higher than some curve, there is a best one. -/
theorem growth_best_from_cover (h : D.Legal) {p₀ : ℝ × ℝ} (h0 : p₀ ∈ Shapes) {K : Set (ℝ × ℝ)} (hK : IsCompact K) (hS : K ⊆ Shapes) (out : ∀ p ∈ Shapes, p ∉ K → profile D (infl p.1 p.2) ≤ profile D (infl p₀.1 p₀.2)) : ∃ a b ψ, BestInflection D a b ψ := by
  have hs : From D 0 := ⟨le_rfl, h.a_nonneg⟩
  have hS' : insert p₀ K ⊆ Shapes := insert_subset h0 hS
  have c : ContinuousOn (fun p : ℝ × ℝ => profile D (infl p.1 p.2)) (insert p₀ K) := by
    rw [continuousOn_iff_continuous_domRestrict]
    refine continuous_iff_seqContinuous.2 fun u p t => ?_
    exact value_inside h hs (fun n => hS' (u n).2) (hS' p.2) ((continuous_subtypeVal.tendsto p).comp t)
  obtain ⟨m, hm, top⟩ := (hK.insert p₀).exists_isMaxOn ⟨p₀, mem_insert _ _⟩ c
  have top := isMaxOn_iff.1 top
  refine ⟨_, m.1, m.2, (inflection_best_iff h).2 ⟨hS' hm, rfl, fun p hp => ?_⟩⟩
  by_cases hk : p ∈ K
  · exact top p (mem_insert_of_mem _ hk)
  · exact (out p hp hk).trans (top p₀ (mem_insert _ _))

/-! ## The slope in `β` over a cell -/

lemma swing_mono {β β' u : ℝ} (hb : β ≤ β') (hu : 0 ≤ u) : ss β u ≤ ss β' u := by
  have c : ∀ β, Continuous fun v => cosh (√β * v) := fun β => by fun_prop
  exact intervalIntegral.integral_mono_on hu ((c β).intervalIntegrable _ _) ((c β').intervalIntegrable _ _) fun v hv => cc_mono hb hv.1

/-- A stretch expects less as `β` grows. -/
lemma expects_less {s β τ a e : ℝ} (hβ : 0 ≤ β) (hτ : 0 ≤ τ) (ha : s ≤ a) (he : a < e) : 0 ≤ ySl β τ (a - s) + ySl β τ (e - s) - sSl β (e - a) := by
  have a0 := sub_nonneg.2 ha
  have e0 : 0 ≤ e - s := by linarith
  have w : 0 < e - a := sub_pos.2 he
  have d := (((y_within hβ hτ a0).add (y_within hβ hτ e0)).sub (s_within hβ w))
  have t := (hasDerivWithinAt_iff_tendsto_slope' self_notMem_Ioi).1 (d.mono Ioi_subset_Ici_self)
  have yp : ∀ β' t, 0 ≤ t → 0 < yy β' τ t := fun β' t ht => yy_pos hτ ht
  have form : ∀ β', 0 ≤ β' → log (yy β' τ (a - s)) + log (yy β' τ (e - s)) - log (ss β' (e - a)) = -log (∫ t in (a - s)..(e - s), 1 / yy β' τ t ^ 2) := fun β' hb => by
    rw [growth_curve_integral hb hτ a0 (by linarith), sub_sub_sub_cancel_right, log_div (ss_pos _ w).ne' (mul_pos (yp _ _ a0) (yp _ _ e0)).ne', log_mul (yp _ _ a0).ne' (yp _ _ e0).ne']; ring
  have pos : ∀ β', 0 ≤ β' → 0 < ∫ t in (a - s)..(e - s), 1 / yy β' τ t ^ 2 := fun β' hb => by
    rw [growth_curve_integral hb hτ a0 (by linarith), sub_sub_sub_cancel_right]; exact div_pos (ss_pos _ w) (mul_pos (yp _ _ a0) (yp _ _ e0))
  refine ge_of_tendsto t ?_
  filter_upwards [self_mem_nhdsWithin] with β' hb
  have hb : β < β' := hb
  have hb0 := hβ.trans hb.le
  rw [slope_def_field]
  refine div_nonneg (sub_nonneg.2 ?_) (sub_pos.2 hb).le
  simp only [Pi.add_apply, Pi.sub_apply]
  rw [form β hβ, form β' hb0, neg_le_neg_iff]
  refine log_le_log (pos β' hb0) (intervalIntegral.integral_mono_on (by linarith) (early_int hb0 hτ a0 (by linarith)) (early_int hβ hτ a0 (by linarith)) fun t ht => ?_)
  have t0 := a0.trans ht.1
  refine one_div_le_one_div_of_le (pow_pos (yp _ _ t0) 2) (pow_le_pow_left₀ (yp _ _ t0).le ?_ 2)
  unfold yy; exact add_le_add (cc_mono hb.le t0) (mul_le_mul_of_nonneg_left (swing_mono hb.le t0) hτ)

/-- After Theorem 12 of growth.rst: the slope of `P` in `β` over a cell, `0 ≤ β ≤ far` and `lo ≤ τ ≤ hi`, from its parts at the corners. `top` and `bot` are planes above and below the log of what each stretch expects. -/
theorem growth_early_falls (h : D.Legal) {s β τ far lo hi : ℝ} (hs : From D s) (hβ : 0 ≤ β) (hf : β ≤ far) (h0 : 0 ≤ lo) (h1 : lo ≤ τ) (h2 : τ ≤ hi) {bot top : σ → ℝ}
    (hj : ∀ j, exp (bot j) ≤ expd (fun _ => 0) (fun t => log (yy β τ (t - s))) (fun w => log (ss β w)) (D.a j) (D.e j) ∧ expd (fun _ => 0) (fun t => log (yy β τ (t - s))) (fun w => log (ss β w)) (D.a j) (D.e j) ≤ exp (top j))
    (test : ∑ i, D.w i * -(2 * ySl far hi (D.x i - s)) + ∑ k, D.n k * (sSl 0 (D.r k - D.l k) - ySl far hi (D.l k - s) - ySl far hi (D.r k - s)) + D.N * ∑ j, exp (top j) / (∑ j, exp (bot j)) * (ySl 0 lo (D.a j - s) + ySl 0 lo (D.e j - s) - sSl far (D.e j - D.a j)) < 0) :
    earlyS D s β τ < 0 := by
  have := some_stretch h
  have hτ := h0.trans h1
  have yl : ∀ u, 0 ≤ u → ySl far hi u ≤ ySl β τ u := fun u hu => ((growth_slope_falls hu).2.1 (hβ.trans hf) hτ h2).trans ((growth_slope_falls hu).1 hβ hf hτ)
  have yh : ∀ u, 0 ≤ u → ySl β τ u ≤ ySl 0 lo u := fun u hu => ((growth_slope_falls hu).1 le_rfl hβ hτ).trans ((growth_slope_falls hu).2.1 le_rfl h0 h1)
  have sl : ∀ u, 0 < u → sSl far u ≤ sSl β u ∧ sSl β u ≤ sSl 0 u := fun u hu => ⟨(growth_slope_falls hu.le).2.2 hu hβ hf, (growth_slope_falls hu.le).2.2 hu le_rfl hβ⟩
  refine lt_of_le_of_lt ?_ test
  unfold earlyS chartS
  refine add_le_add (add_le_add (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (h.w_pos i).le) (Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left ?_ (h.n_pos k).le)) (mul_le_mul_of_nonneg_left ?_ h.N_pos.le)
  · linarith [yl _ (sub_nonneg.2 (from_x h hs i))]
  · linarith [yl _ (sub_nonneg.2 (from_l h hs k)), yl (D.r k - s) (by linarith [from_l h hs k, h.l_lt k]), (sl _ (sub_pos.2 (h.l_lt k))).2]
  · set E := fun j => expd (fun _ => 0) (fun t => log (yy β τ (t - s))) (fun w => log (ss β w)) (D.a j) (D.e j)
    have B : 0 < ∑ j, exp (bot j) := Finset.sum_pos (fun j _ => exp_pos _) Finset.univ_nonempty
    rw [Finset.sum_div]
    refine Finset.sum_le_sum fun j _ => ?_
    have v0 := expects_less (β := β) (τ := τ) hβ hτ (hs.2 j) (h.a_lt j)
    have v1 := yh _ (sub_nonneg.2 (hs.2 j))
    have v2 := yh (D.e j - s) (by linarith [hs.2 j, h.a_lt j])
    have v3 := (sl _ (sub_pos.2 (h.a_lt j))).1
    rw [mul_div_right_comm]
    exact mul_le_mul (div_le_div₀ (exp_pos _).le (hj j).2 B (Finset.sum_le_sum fun j _ => (hj j).1)) (by linarith) v0 (div_nonneg (exp_pos _).le B.le)

/-! ## The slope in `q` over a cell -/

lemma G_sub {f g : ℝ → ℝ} (hf : Continuous f) (hg : Continuous g) : D.G (fun t => f t - g t) = D.G f - D.G g := by
  unfold History.G; rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun j _ => intervalIntegral.integral_sub (hf.intervalIntegrable _ _) (hg.intervalIntegrable _ _)

lemma G_mul (c : ℝ) (f : ℝ → ℝ) : D.G (fun t => c * f t) = c * D.G f := by
  unfold History.G; rw [Finset.mul_sum]; simp only [intervalIntegral.integral_const_mul]

lemma G_mono (h : D.Legal) {f g : ℝ → ℝ} (hf : Continuous f) (hg : Continuous g) (le : ∀ t, 0 ≤ t → f t ≤ g t) : D.G f ≤ D.G g :=
  Finset.sum_le_sum fun j _ => intervalIntegral.integral_mono_on (h.a_lt j).le (hf.intervalIntegrable _ _) (hg.intervalIntegrable _ _) fun t ht => le t ((h.a_nonneg j).trans ht.1)

lemma tt_cont (b : ℝ) {q : ℝ} (hq : 0 ≤ q) : Continuous (tt b q) ∧ Continuous (rise b q) := by
  have c1 : Continuous fun t => exp (b * t) := by fun_prop
  have c2 : Continuous fun t => 1 + q * exp (b * t) := by fun_prop
  exact ⟨c1.div c2 fun t => (rise_den hq b t).ne', c1.div (c2.pow 2) fun t => (pow_pos (rise_den hq b t) 2).ne'⟩

/-- The sum of the page, as an integral: what a stretch expects times `T(a) + T(e)` is the integral of `2 T r`. -/
lemma ends_int {b q : ℝ} (hb : 0 < b) (hq : 0 ≤ q) {l r : ℝ} (hr : l < r) : (∫ t in l..r, 2 * (tt b q t * rise b q t)) = (∫ t in l..r, rise b q t) * (tt b q l + tt b q r) := by
  have d : ∀ t, HasDerivAt (tt b q) (b * rise b q t) t := fun t => by
    have p := (rise_den hq b t).ne'
    have d1 : HasDerivAt (fun t => exp (b * t)) (exp (b * t) * b) t := by simpa using ((hasDerivAt_id t).const_mul b).exp
    refine (d1.div ((d1.const_mul q).const_add 1) p).congr_deriv ?_
    unfold rise; ring
  obtain ⟨c1, c2⟩ := tt_cont b hq
  have c12 : Continuous fun t => 2 * (tt b q t * rise b q t) := continuous_const.mul (c1.mul c2)
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun t => tt b q t ^ 2 / b) (fun t _ => ?_) (c12.intervalIntegrable _ _),
    intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun t => tt b q t / b) (fun t _ => ?_) (c2.intervalIntegrable _ _)]
  · ring
  · exact ((d t).div_const b).congr_deriv (by field_simp)
  · exact (((d t).pow 2).div_const b).congr_deriv (by push_cast; field_simp)

/-- The mean of `T` under the rate is at most the mean of `e^(h t)` under `e^(h t)`, for any `b ≤ h` and any `q`. -/
lemma later_share (h : D.Legal) {b hi q : ℝ} (hb0 : 0 ≤ b) (hb : b ≤ hi) (hh : 0 < hi) (hq : 0 ≤ q) : D.G (fun t => tt b q t * rise b q t) * D.G (fun t => exp (hi * t)) ≤ D.G (fun t => exp (hi * t) * exp (hi * t)) * D.G (rise b q) := by
  have := some_stretch h
  obtain ⟨c1, c2⟩ := tt_cont b hq
  have ce : Continuous fun t => exp (hi * t) := by fun_prop
  have pe : 0 < D.G fun t => exp (hi * t) := Finset.sum_pos (fun j _ => intervalIntegral.intervalIntegral_pos_of_pos (ce.intervalIntegrable _ _) (fun t => exp_pos _) (h.a_lt j)) Finset.univ_nonempty
  have pe2 : 0 < D.G fun t => exp (hi * t) * exp (hi * t) := Finset.sum_pos (fun j _ => intervalIntegral.intervalIntegral_pos_of_pos ((ce.mul ce).intervalIntegrable _ _) (fun t => mul_pos (exp_pos _) (exp_pos _)) (h.a_lt j)) Finset.univ_nonempty
  set m := D.G (fun t => exp (hi * t) * exp (hi * t)) / D.G (fun t => exp (hi * t)) with em
  have pm : 0 < m := div_pos pe2 pe
  -- the part of the rate beside `e^(h t)`, which falls
  let φ : ℝ → ℝ := fun t => exp ((b - hi) * t) / (1 + q * exp (b * t)) ^ 2
  have pos : ∀ t, 0 < (1 + q * exp (b * t)) ^ 2 := fun t => pow_pos (rise_den hq b t) 2
  have cφ : Continuous φ := by
    have c3 : Continuous fun t => exp ((b - hi) * t) := by fun_prop
    have c4 : Continuous fun t => (1 + q * exp (b * t)) ^ 2 := by fun_prop
    exact c3.div c4 fun t => (pos t).ne'
  have eφ : ∀ t, rise b q t = φ t * exp (hi * t) := fun t => by
    have : exp (b * t) = exp ((b - hi) * t) * exp (hi * t) := by rw [← exp_add]; ring_nf
    unfold rise; simp only [φ]; rw [div_mul_eq_mul_div, ← this]
  have falls : ∀ x y, x ≤ y → φ y ≤ φ x := fun x y hxy => by
    refine div_le_div₀ (exp_pos _).le (exp_le_exp.2 ?_) (pos x) (pow_le_pow_left₀ (rise_den hq b x).le ?_ 2)
    · have := mul_le_mul_of_nonneg_left hxy (sub_nonneg.2 hb); linarith
    · have := mul_le_mul_of_nonneg_left (exp_le_exp.2 (mul_le_mul_of_nonneg_left hxy hb0)) hq; linarith
  set t0 := log m / hi with et0
  have e0 : exp (hi * t0) = m := by rw [et0, mul_div_cancel₀ _ hh.ne', exp_log pm]
  have sign : ∀ t, (exp (hi * t) - m) * (φ t - φ t0) * exp (hi * t) ≤ 0 := fun t => by
    refine mul_nonpos_of_nonpos_of_nonneg ?_ (exp_pos _).le
    rcases le_total t t0 with l | l
    · exact mul_nonpos_of_nonpos_of_nonneg (by rw [← e0]; exact sub_nonpos.2 (exp_le_exp.2 (mul_le_mul_of_nonneg_left l hh.le))) (sub_nonneg.2 (falls _ _ l))
    · exact mul_nonpos_of_nonneg_of_nonpos (by rw [← e0]; exact sub_nonneg.2 (exp_le_exp.2 (mul_le_mul_of_nonneg_left l hh.le))) (sub_nonpos.2 (falls _ _ l))
  have cA : Continuous fun t => exp (hi * t) * rise b q t := ce.mul c2
  have cB : Continuous fun t => m * rise b q t := continuous_const.mul c2
  have cC : Continuous fun t => φ t0 * (exp (hi * t) * exp (hi * t)) := continuous_const.mul (ce.mul ce)
  have cD : Continuous fun t => φ t0 * (m * exp (hi * t)) := continuous_const.mul (continuous_const.mul ce)
  have le := G_mono h (cA.sub cB) (cC.sub cD) fun t _ => by
    simp only [Pi.sub_apply]; rw [eφ t]; linear_combination sign t
  have x1 : D.G (fun t => exp (hi * t) * rise b q t - m * rise b q t) = D.G (fun t => exp (hi * t) * rise b q t) - m * D.G (rise b q) := by rw [G_sub cA cB, G_mul m (rise b q)]
  have x2 : D.G (fun t => φ t0 * (exp (hi * t) * exp (hi * t)) - φ t0 * (m * exp (hi * t))) = 0 := by
    rw [G_sub cC cD, G_mul (φ t0) fun t => exp (hi * t) * exp (hi * t), G_mul (φ t0) fun t => m * exp (hi * t), G_mul m fun t => exp (hi * t), em, div_mul_cancel₀ _ pe.ne', sub_self]
  have le' : D.G (fun t => exp (hi * t) * rise b q t) - m * D.G (rise b q) ≤ 0 := by rw [← x1, ← x2]; exact le
  have small : D.G (fun t => tt b q t * rise b q t) ≤ D.G fun t => exp (hi * t) * rise b q t := G_mono h (c1.mul c2) cA fun t ht => by
    refine mul_le_mul_of_nonneg_right ?_ (div_pos (exp_pos _) (pos t)).le
    have a : tt b q t ≤ exp (b * t) := div_le_self (exp_pos _).le (by have := mul_nonneg hq (exp_pos (b * t)).le; linarith)
    exact a.trans (exp_le_exp.2 (mul_le_mul_of_nonneg_right hb ht))
  have fin : D.G (fun t => tt b q t * rise b q t) ≤ m * D.G (rise b q) := by linarith
  calc _ ≤ m * D.G (rise b q) * D.G (fun t => exp (hi * t)) := mul_le_mul_of_nonneg_right fin pe.le
    _ = _ := by rw [em]; field_simp

/-- What a stretch from `a` to `e` expects of the rate, as the package has it. -/
noncomputable def spanOf (b q a e : ℝ) : ℝ := expd (fun t => b * t) (fun t => log (1 + q * exp (b * t))) (fun w => log (ee b w)) a e

lemma spanOf_eq {b q : ℝ} (hq : 0 ≤ q) {a e : ℝ} (h : a < e) : spanOf b q a e = ∫ t in a..e, rise b q t := (rise_int hq h).symm

/-- After Theorem 12 of growth.rst: the slope of `P` in `q` over a cell, `lo ≤ b ≤ hi` and `0 ≤ q ≤ far`, from its parts at the corners. With one stretch, or in any case, the last sum may be the greatest `e^(hi a) + e^(hi e)` instead. -/
theorem growth_rise_falls (h : D.Legal) {b q lo hi far : ℝ} (hb : 0 < b) (h1 : lo ≤ b) (h2 : b ≤ hi) (hq : 0 ≤ q) (hf : q ≤ far)
    (test : D.N * ((∑ j, spanOf hi 0 (D.a j) (D.e j) * (exp (hi * D.a j) + exp (hi * D.e j))) / ∑ j, spanOf lo far (D.a j) (D.e j)) < ∑ i, D.w i * (2 * tt lo far (D.x i)) + ∑ k, D.n k * (tt lo far (D.l k) + tt lo far (D.r k)) ∨
      ∃ U, (∀ j, exp (hi * D.a j) + exp (hi * D.e j) ≤ U) ∧ D.N * U < ∑ i, D.w i * (2 * tt lo far (D.x i)) + ∑ k, D.n k * (tt lo far (D.l k) + tt lo far (D.r k))) :
    riseS D b q < 0 := by
  have := some_stretch h
  have hh := hb.trans_le h2
  have hfar := hq.trans hf
  have x0 := from_x h (s := 0) ⟨le_rfl, h.a_nonneg⟩
  have T : ∀ t, 0 ≤ t → tt lo far t ≤ tt b q t := fun t ht => ((growth_part_monotone ht).1 hfar h1).trans ((growth_part_monotone ht).2 hq hf)
  have R : ∑ j, spanOf b q (D.a j) (D.e j) = D.G (rise b q) := Finset.sum_congr rfl fun j _ => spanOf_eq hq (h.a_lt j)
  have Rp : ∀ j, 0 < spanOf b q (D.a j) (D.e j) := fun j => exp_pos _
  have RG : 0 < D.G (rise b q) := by rw [← R]; exact Finset.sum_pos (fun j _ => Rp j) Finset.univ_nonempty
  have eS : riseS D b q = -(∑ i, D.w i * (2 * tt b q (D.x i)) + ∑ k, D.n k * (tt b q (D.l k) + tt b q (D.r k))) + D.N * ((∑ j, spanOf b q (D.a j) (D.e j) * (tt b q (D.a j) + tt b q (D.e j))) / D.G (rise b q)) := by
    rw [← R]; unfold riseS chartS spanOf
    have a1 : ∑ i, D.w i * -(2 * tt b q (D.x i)) = -∑ i, D.w i * (2 * tt b q (D.x i)) := by rw [← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
    have a2 : ∑ k, D.n k * (0 - tt b q (D.l k) - tt b q (D.r k)) = -∑ k, D.n k * (tt b q (D.l k) + tt b q (D.r k)) := by rw [← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
    simp only [sub_zero]; rw [a1, a2]; ring
  have down : ∑ i, D.w i * (2 * tt lo far (D.x i)) + ∑ k, D.n k * (tt lo far (D.l k) + tt lo far (D.r k)) ≤ ∑ i, D.w i * (2 * tt b q (D.x i)) + ∑ k, D.n k * (tt b q (D.l k) + tt b q (D.r k)) :=
    add_le_add (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (by linarith [T _ (x0 i)]) (h.w_pos i).le)
      (Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (add_le_add (T _ (h.l_nonneg k)) (T _ ((h.l_nonneg k).trans (h.l_lt k).le))) (h.n_pos k).le)
  suffices U : (∑ j, spanOf b q (D.a j) (D.e j) * (tt b q (D.a j) + tt b q (D.e j))) / D.G (rise b q) ≤ (∑ j, spanOf hi 0 (D.a j) (D.e j) * (exp (hi * D.a j) + exp (hi * D.e j))) / (∑ j, spanOf lo far (D.a j) (D.e j)) ∧
      ∀ U, (∀ j, exp (hi * D.a j) + exp (hi * D.e j) ≤ U) → (∑ j, spanOf b q (D.a j) (D.e j) * (tt b q (D.a j) + tt b q (D.e j))) / D.G (rise b q) ≤ U by
    rw [eS]
    rcases test with t | ⟨V, hV, t⟩
    · have := mul_le_mul_of_nonneg_left U.1 h.N_pos.le; linarith
    · have := mul_le_mul_of_nonneg_left (U.2 V hV) h.N_pos.le; linarith
  constructor
  · obtain ⟨c1, c2⟩ := tt_cont b hq
    have ce : Continuous fun t => exp (hi * t) := by fun_prop
    have L : ∑ j, spanOf lo far (D.a j) (D.e j) ≤ D.G fun t => exp (hi * t) := by
      have : ∑ j, spanOf lo far (D.a j) (D.e j) = D.G (rise lo far) := Finset.sum_congr rfl fun j _ => spanOf_eq hfar (h.a_lt j)
      rw [this]
      refine G_mono h (tt_cont lo hfar).2 ce fun t ht => ?_
      have : 1 ≤ (1 + far * exp (lo * t)) ^ 2 := one_le_pow₀ (by have := mul_nonneg hfar (exp_pos (lo * t)).le; linarith)
      exact (div_le_self (exp_pos _).le this).trans (exp_le_exp.2 (mul_le_mul_of_nonneg_right (h1.trans h2) ht))
    have Lp : 0 < ∑ j, spanOf lo far (D.a j) (D.e j) := Finset.sum_pos (fun j _ => exp_pos _) Finset.univ_nonempty
    have s1 : ∑ j, spanOf b q (D.a j) (D.e j) * (tt b q (D.a j) + tt b q (D.e j)) = 2 * D.G fun t => tt b q t * rise b q t := by
      rw [← G_mul]; exact Finset.sum_congr rfl fun j _ => by rw [ends_int hb hq (h.a_lt j), spanOf_eq hq (h.a_lt j)]
    have s2 : ∑ j, spanOf hi 0 (D.a j) (D.e j) * (exp (hi * D.a j) + exp (hi * D.e j)) = 2 * D.G fun t => exp (hi * t) * exp (hi * t) := by
      rw [← G_mul]; refine Finset.sum_congr rfl fun j _ => ?_
      have t0 : ∀ t, tt hi 0 t = exp (hi * t) := fun t => by simp [tt]
      have r0 : ∀ t, rise hi 0 t = exp (hi * t) := fun t => by simp [rise]
      have := ends_int hh le_rfl (h.a_lt j)
      simp only [t0, r0] at this
      rw [this, spanOf_eq le_rfl (h.a_lt j)]; simp only [r0]
    have ls := later_share h hb.le h2 hh hq
    have PE : 0 < D.G fun t => exp (hi * t) := Lp.trans_le L
    have pe2 : 0 ≤ D.G fun t => exp (hi * t) * exp (hi * t) := Finset.sum_nonneg fun j _ => intervalIntegral.integral_nonneg (h.a_lt j).le fun t _ => (mul_pos (exp_pos _) (exp_pos _)).le
    rw [s1, s2]
    refine le_trans (b := 2 * (D.G fun t => exp (hi * t) * exp (hi * t)) / D.G fun t => exp (hi * t)) ?_ (div_le_div_of_nonneg_left (by positivity) Lp L)
    rw [div_le_div_iff₀ RG PE]; linarith
  · intro U hU
    rw [div_le_iff₀ RG, ← R, Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    have a : ∀ t, 0 ≤ t → tt b q t ≤ exp (hi * t) := fun t ht =>
      (div_le_self (exp_pos _).le (by have := mul_nonneg hq (exp_pos (b * t)).le; linarith)).trans (exp_le_exp.2 (mul_le_mul_of_nonneg_right h2 ht))
    rw [mul_comm U]
    exact mul_le_mul_of_nonneg_left ((add_le_add (a _ (h.a_nonneg j)) (a _ ((h.a_nonneg j).trans (h.a_lt j).le))).trans (hU j)) (Rp j).le

end Surpyval.GrowthInflectionNone

#print axioms Surpyval.GrowthInflectionNone.growth_no_best
#print axioms Surpyval.GrowthInflectionNone.growth_best_from_cover
#print axioms Surpyval.GrowthInflectionNone.growth_early_falls
#print axioms Surpyval.GrowthInflectionNone.growth_rise_falls
