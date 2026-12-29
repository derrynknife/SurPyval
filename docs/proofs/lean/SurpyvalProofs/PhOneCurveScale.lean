import SurpyvalProofs.PhOneCurveBaseline
import SurpyvalProofs.RegressionsNumbersNormal

/-!
# The baselines, and that the shape alone is not enough

Theorem 10 of `docs/proofs/ph_one_curve.rst` (`loglogistic_two_peaks`, `lognormal_two_peaks`), and that the baselines which the page names are baselines in the sense of Theorem 9: `weibull_baseline` (an Exponential with the shape 1), `gompertz_baseline`, `loglogistic_baseline`, `lognormal_baseline`. `loglogistic_middle` is the middle rule of a LogLogistic for a failure watched from the start.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.PhOneCurveScale

open Surpyval.PhOneCurveRows Surpyval.PhOneCurveForms Surpyval.PhOneCurveBaseline Surpyval.RegressionsCurves Surpyval.RegressionsLaw Surpyval.RegressionsNumbersNormal

/-! ## The baselines -/

/-- What makes a baseline: its slope above 0, its value and its limit at 0, and its limit far out. -/
lemma baseline_of {H h : ℝ → ℝ} (zero : H 0 = 0) (c0 : Tendsto H (𝓝[>] 0) (𝓝 0)) (far : Tendsto H atTop atTop) (slope : ∀ x, 0 < x → HasDerivAt H (h x) x) (pos : ∀ x, 0 < x → 0 < h x) : Baseline H h := by
  have cont : ContinuousOn H (Ici 0) := fun x hx => by
    rcases (show 0 ≤ x from hx).eq_or_lt with rfl | hx
    · have : ContinuousWithinAt H (Ioi 0) 0 := by unfold ContinuousWithinAt; rw [zero]; exact c0
      exact continuousWithinAt_Ioi_iff_Ici.1 this
    · exact (slope x hx).continuousAt.continuousWithinAt
  refine ⟨zero, cont, strictMonoOn_of_deriv_pos (convex_Ici 0) cont fun x hx => ?_, far, slope, pos⟩
  rw [interior_Ici] at hx
  rw [(slope x hx).deriv]; exact pos x hx

/-- **Weibull**, `(t / α)^β`; an Exponential with `β = 1`. -/
theorem weibull_baseline {α β : ℝ} (ha : 0 < α) (hb : 0 < β) : Baseline (fun t => (t / α) ^ β) fun t => β / α * (t / α) ^ (β - 1) := by
  have c : Continuous fun t : ℝ => (t / α) ^ β := (continuous_id.div_const α).rpow_const fun _ => Or.inr hb.le
  refine baseline_of (by simp [zero_rpow hb.ne']) ?_ ((tendsto_rpow_atTop hb).comp (tendsto_id.atTop_div_const ha)) (fun x hx => ?_) fun x hx => by positivity
  · have := c.tendsto 0; simp only [zero_div, zero_rpow hb.ne'] at this; exact this.mono_left nhdsWithin_le_nhds
  · have := ((hasDerivAt_id x).div_const α).rpow_const (p := β) (Or.inl (by simp only [id]; positivity))
    refine (show HasDerivAt (fun t : ℝ => (t / α) ^ β) _ x from this).congr_deriv ?_
    simp only [id]; ring

/-- **Gompertz** whose hazard rises, `(r / c) (e^(c t) - 1)`. -/
theorem gompertz_baseline {c r : ℝ} (hc : 0 < c) (hr : 0 < r) : Baseline (fun t => r / c * (exp (c * t) - 1)) fun t => r * exp (c * t) := by
  have cc : Continuous fun t : ℝ => r / c * (exp (c * t) - 1) := by fun_prop
  refine baseline_of (by simp) ?_ ?_ (fun x _ => ?_) fun x _ => by positivity
  · have := cc.tendsto 0; simp only [mul_zero, exp_zero, sub_self] at this; exact this.mono_left nhdsWithin_le_nhds
  · exact (tendsto_atTop_add_const_right _ (-1) (tendsto_exp_atTop.comp (tendsto_id.const_mul_atTop hc))).const_mul_atTop (by positivity)
  · have := (((((hasDerivAt_id x).const_mul c).exp).sub_const 1).const_mul (r / c))
    refine (show HasDerivAt (fun t : ℝ => r / c * (exp (c * t) - 1)) _ x from this).congr_deriv ?_
    simp only [id]; field_simp

/-- **LogLogistic**, `log (1 + (t / α)^β)`. -/
theorem loglogistic_baseline {α β : ℝ} (ha : 0 < α) (hb : 0 < β) : Baseline (fun t => log (1 + (t / α) ^ β)) fun t => β / α * (t / α) ^ (β - 1) / (1 + (t / α) ^ β) := by
  have W := weibull_baseline ha hb
  refine baseline_of (by simp [zero_rpow hb.ne']) ?_ (tendsto_log_atTop.comp (tendsto_atTop_add_const_left _ 1 W.far)) (fun x hx => ?_) fun x hx => div_pos (W.pos x hx) (by positivity)
  · have c0 : Tendsto (fun t : ℝ => (t / α) ^ β) (𝓝[>] 0) (𝓝 0) := by
      have c : Continuous fun t : ℝ => (t / α) ^ β := (continuous_id.div_const α).rpow_const fun _ => Or.inr hb.le
      have := c.tendsto 0
      simp only [zero_div, zero_rpow hb.ne'] at this
      exact this.mono_left nhdsWithin_le_nhds
    have := (c0.const_add 1).log (by norm_num)
    simpa using this
  · have p : 0 < 1 + (x / α) ^ β := by positivity
    exact ((W.slope x hx).const_add 1).log p.ne'

/-- The cumulative hazard of a **LogNormal**, `-log (1 - Φ((log t - μ) / σ))`, 0 at the age 0. -/
noncomputable def lognormalH (μ σ t : ℝ) : ℝ := if t ≤ 0 then 0 else cumHaz normalLaw ((log t - μ) / σ)
/-- Its hazard. -/
noncomputable def lognormalh (μ σ t : ℝ) : ℝ := hazN ((log t - μ) / σ) / (σ * t)

lemma lognormalH_of {μ σ t : ℝ} (ht : 0 < t) : lognormalH μ σ t = cumHaz normalLaw ((log t - μ) / σ) := ite_eq_right (not_le.2 ht)

/-- `H ≥ v² / 2` for `v ≥ 0`. -/
lemma cum_ge {v : ℝ} (hv : 0 ≤ v) : v ^ 2 / 2 ≤ cumHaz normalLaw v := by
  have d : ∀ v, HasDerivAt (fun v => cumHaz normalLaw v - v ^ 2 / 2) (hazN v - v) v := fun v => by
    refine (cum_slope v).sub (((hasDerivAt_pow 2 v).div_const 2).congr_deriv ?_); push_cast; ring
  have mono : Monotone fun v => cumHaz normalLaw v - v ^ 2 / 2 := monotone_of_deriv_nonneg (fun v => (d v).differentiableAt) fun v => by rw [(d v).deriv]; linarith [lt_hazN v]
  have := mono hv
  norm_num at this; linarith [cumHaz_pos normalLaw 0]

theorem lognormal_baseline {μ σ : ℝ} (hs : 0 < σ) : Baseline (lognormalH μ σ) (lognormalh μ σ) := by
  have far : Tendsto (cumHaz normalLaw) atTop atTop := by
    refine tendsto_atTop_mono' _ (f₁ := fun v : ℝ => v / 2) ?_ (tendsto_id.atTop_div_const two_pos)
    filter_upwards [eventually_ge_atTop 1] with v hv
    have := cum_ge (show 0 ≤ v by linarith); nlinarith
  refine baseline_of (ite_eq_left le_rfl) ?_ ?_ (fun x hx => ?_) fun x hx => div_pos (hazN_pos _) (mul_pos hs hx)
  · have l : Tendsto (fun t : ℝ => (log t - μ) / σ) (𝓝[>] 0) atBot := (tendsto_atBot_add_const_right _ (-μ) tendsto_log_nhdsGT_zero).atBot_div_const hs
    refine (cum_atBot.comp l).congr' ?_
    filter_upwards [self_mem_nhdsWithin] with t ht using (lognormalH_of ht).symm
  · have l : Tendsto (fun t : ℝ => (log t - μ) / σ) atTop atTop := (tendsto_atTop_add_const_right _ (-μ) tendsto_log_atTop).atTop_div_const hs
    refine (far.comp l).congr' ?_
    filter_upwards [eventually_gt_atTop 0] with t ht using (lognormalH_of ht).symm
  · have d := (cum_slope ((log x - μ) / σ)).comp x (((hasDerivAt_log hx.ne').sub_const μ).div_const σ)
    refine ((show HasDerivAt (fun t => cumHaz normalLaw ((log t - μ) / σ)) _ x from d).congr_deriv ?_).congr_of_eventuallyEq ?_
    · unfold lognormalh; have := hs.ne'; have := hx.ne'; field_simp
    · filter_upwards [lt_mem_nhds hx] with t ht using lognormalH_of ht

/-- With a LogLogistic baseline a failure at `a` watched from the start, in a window to `r`, has the middle rule exactly if `r^β ≤ 2 a^β + a^(2β) / α^β`: wherever the Weibull with the same shape has it (`r^β ≤ 2 a^β`), and further. -/
theorem loglogistic_middle {α β a r n : ℝ} (ha : 0 < α) (hb : 0 < β) (h0 : 0 < a) (hr : 0 < r) : BaseMiddle (fun t => log (1 + (t / α) ^ β)) ⟨.failedAt a, 0, (r : ℝ), n⟩ ↔ r ^ β ≤ 2 * a ^ β + a ^ (2 * β) / α ^ β := by
  have A : 0 < α ^ β := rpow_pos_of_pos ha β
  have p1 : 0 < 1 + (a / α) ^ β := by positivity
  have p2 : 0 < 1 + (r / α) ^ β := by positivity
  have e : BaseMiddle (fun t => log (1 + (t / α) ^ β)) ⟨.failedAt a, 0, (r : ℝ), n⟩ ↔ log (1 + (r / α) ^ β) ≤ log (1 + (a / α) ^ β) + log (1 + (a / α) ^ β) := by
    unfold BaseMiddle
    constructor
    · intro k; have := k a r rfl rfl; simpa [zero_rpow hb.ne', Row.start] using this
    · intro k q r' hq hr'
      obtain rfl := WithTop.coe_injective (show ((a : ℝ) : WithTop ℝ) = q from hq)
      obtain rfl := WithTop.coe_injective (show ((r : ℝ) : WithTop ℝ) = r' from hr')
      simpa [zero_rpow hb.ne', Row.start] using k
  rw [e, ← log_mul p1.ne' p1.ne', log_le_log_iff p2 (mul_pos p1 p1), div_rpow hr.le ha.le, div_rpow h0.le ha.le, two_mul β, rpow_add h0]
  have k1 : (1 + r ^ β / α ^ β ≤ (1 + a ^ β / α ^ β) * (1 + a ^ β / α ^ β)) ↔ (1 + r ^ β / α ^ β) * α ^ β ≤ (1 + a ^ β / α ^ β) * (1 + a ^ β / α ^ β) * α ^ β := (mul_le_mul_iff_left₀ A).symm
  rw [k1]
  have k2 : (1 + r ^ β / α ^ β) * α ^ β = α ^ β + r ^ β := by field_simp
  have k3 : (1 + a ^ β / α ^ β) * (1 + a ^ β / α ^ β) * α ^ β = α ^ β + (2 * a ^ β + a ^ β * a ^ β / α ^ β) := by field_simp; ring
  rw [k2, k3, add_le_add_iff_left]

/-! ## Theorem 10: a likelihood in the scale and one coefficient -/

/-- One unit without the covariate that failed at `x`, and `n` with it that failed at 1. -/
noncomputable def twoAges (x n : ℝ) : List (PHRow 1) := [⟨⟨.failedAt x, 0, ⊤, 1⟩, ![0]⟩, ⟨⟨.failedAt 1, 0, ⊤, n⟩, ![1]⟩]

/-- The log rate is the coefficient times the covariate: no number for the level. -/
noncomputable def coefficient (z : Fin 1 → ℝ) : ℝ →L[ℝ] ℝ := z 0 • ContinuousLinearMap.id ℝ ℝ

lemma coefficient_apply (z : Fin 1 → ℝ) (g : ℝ) : coefficient z g = z 0 * g := rfl

/-- What is left once the best coefficient is put in. -/
noncomputable def profile (H h : ℝ → ℝ) (x n : ℝ) : ℝ := (log (h x) - H x) + n * (log (h 1) - log (H 1) - 1)

variable {H h : ℝ → ℝ} {x n : ℝ}

lemma twoAges_legal (hx : 0 < x) (hn : 0 < n) : ∀ r ∈ twoAges x n, r.row.Legal := by
  intro r hr
  simp only [twoAges, List.mem_cons, List.not_mem_nil, or_false] at hr
  rcases hr with rfl | rfl
  · exact ⟨one_pos, le_rfl, hx, le_top⟩
  · exact ⟨hn, le_rfl, one_pos, le_top⟩

lemma twoAges_lik (hB : Baseline H h) (hx : 0 < x) (g : ℝ) : baseLik (twoAges x n) coefficient H h g = (log (h x) - H x) + n * (log (h 1) + g - exp g * H 1) := by
  have one : ∀ y m s, 0 < y → baseRow H h ⟨.failedAt y, 0, ⊤, m⟩ s = m * (log (h y) + s - exp s * H y) := fun y m s hy => by
    simp only [baseRow, baseBetween]
    rw [hB.zero, zero_mul, neg_zero, exp_zero, log_one, sub_zero, log_mul (mul_pos (exp_pos s) (hB.pos y hy)).ne' (exp_ne_zero _), log_mul (exp_ne_zero s) (hB.pos y hy).ne', log_exp, log_exp]; ring
  simp only [baseLik, twoAges, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, coefficient_apply]
  rw [one x 1 _ hx, one 1 n _ one_pos]
  simp

/-- At each baseline there is one best coefficient, `e^γ = 1 / H(1)`. -/
lemma twoAges_best (hB : Baseline H h) (hx : 0 < x) (hn : 0 < n) : Highest (baseLik (twoAges x n) coefficient H h) univ (-log (H 1)) ∧ baseLik (twoAges x n) coefficient H h (-log (H 1)) = profile H h x n := by
  have H1 : 0 < H 1 := by rw [← hB.zero]; exact (hB.lt le_rfl zero_le_one).2 one_pos
  have v : baseLik (twoAges x n) coefficient H h (-log (H 1)) = profile H h x n := by
    rw [twoAges_lik hB hx, exp_neg, exp_log H1, inv_mul_cancel₀ H1.ne', profile]; ring
  refine ⟨⟨trivial, fun g _ => ?_⟩, v⟩
  rw [v, twoAges_lik hB hx, profile]
  have := line_sub_exp_le H1 g
  have := mul_le_mul_of_nonneg_left (show log (h 1) + g - exp g * H 1 ≤ log (h 1) - log (H 1) - 1 by linarith) hn.le
  linarith

/-- **The peaks are those of what is left**: Theorem 9 for these rows. -/
lemma twoAges_peak {I : Set ℝ} (hI : IsOpen I) {Hs hs : ℝ → ℝ → ℝ} (hB : ∀ a ∈ I, Baseline (Hs a) (hs a)) (hx : 0 < x) (hn : 0 < n) (hc : ContinuousOn (fun q : ℝ × ℝ => baseLik (twoAges x n) coefficient (Hs q.1) (hs q.1) q.2) (I ×ˢ univ)) {a : ℝ} (ha : a ∈ I)
    (hp : ∀ᶠ a' in 𝓝 a, a' ≠ a → profile (Hs a') (hs a') x n < profile (Hs a) (hs a) x n) : IsPeakOf (fun q : ℝ × ℝ => baseLik (twoAges x n) coefficient (Hs q.1) (hs q.1) q.2) (I ×ˢ univ) (a, -log (Hs a 1)) := by
  have hr := twoAges_legal hx hn
  have rank : FormRank (twoAges x n) coefficient := fun g hg => by
    have := hg ⟨⟨.failedAt 1, 0, ⊤, n⟩, ![1]⟩ (by simp [twoAges]) trivial
    rw [coefficient_apply] at this; simpa using this
  have top : ∀ r ∈ twoAges x n, r.row.r = ⊤ := by
    intro r hr; simp only [twoAges, List.mem_cons, List.not_mem_nil, or_false] at hr; rcases hr with rfl | rfl <;> rfl
  have conc := fun a ha => (base_no_ends (v := coefficient) (hB a ha) hr top rank).1
  have R : curveSet (fun a => baseLik (twoAges x n) coefficient (Hs a) (hs a)) I univ = I := by
    ext a; exact ⟨fun h => h.1, fun h => ⟨h, _, (twoAges_best (hB a h) hx hn).1⟩⟩
  have best : ∀ a ∈ I, highestAt (fun a => baseLik (twoAges x n) coefficient (Hs a) (hs a)) univ a = -log (Hs a 1) := fun a ha =>
    (twoAges_best (hB a ha) hx hn).1.unique (conc a ha) (highestAt_spec ⟨_, (twoAges_best (hB a ha) hx hn).1⟩)
  have val : ∀ a ∈ I, highCurve (fun a => baseLik (twoAges x n) coefficient (Hs a) (hs a)) univ a = profile (Hs a) (hs a) x n := fun a ha => by
    unfold highCurve; rw [best a ha]; exact (twoAges_best (hB a ha) hx hn).2
  refine (isPeak_iff_highCurve hI isOpen_univ hc conc).2 ⟨by rw [R]; exact ha, (best a ha).symm, ?_⟩
  rw [R]
  refine ⟨ha, ?_⟩
  filter_upwards [hp] with a' h' ha' hne
  rw [val a' ha', val a ha]; exact h' hne

/-- Between a place at which an analytic function rises and one further on at which it falls there is a peak. -/
lemma peak_between {f f' : ℝ → ℝ} (hd : ∀ u, HasDerivAt f (f' u) u) (ha : ∀ u, AnalyticAt ℝ f u) {a b : ℝ} (hab : a < b) (h1 : 0 < f' a) (h2 : f' b < 0) : ∃ u ∈ Ioo a b, ∀ᶠ u' in 𝓝 u, u' ≠ u → f u' < f u := by
  obtain ⟨u, hu, hmax⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.2 hab.le) (fun x _ => (hd x).continuousAt.continuousWithinAt : ContinuousOn f (Icc a b))
  -- neither end is the highest
  have ne1 : u ≠ a := by
    rintro rfl
    have := (hd u).tendsto_slope_zero_right
    obtain ⟨t, ht, h3⟩ := ((this.eventually (lt_mem_nhds h1)).and (Ioo_mem_nhdsGT (sub_pos.2 hab))).exists
    have := hmax (show u + t ∈ Icc u b from ⟨by linarith [h3.1], by linarith [h3.2]⟩)
    rw [smul_eq_mul] at ht
    have := pos_of_mul_pos_right ht (inv_pos.2 h3.1).le
    have k : f (u + t) ≤ f u := by assumption
    linarith
  have ne2 : u ≠ b := by
    rintro rfl
    have := (hd u).tendsto_slope_zero_left
    obtain ⟨t, ht, h3⟩ := ((this.eventually (gt_mem_nhds h2)).and (Ioo_mem_nhdsLT (show a - u < 0 by linarith))).exists
    have k : f (u + t) ≤ f u := hmax (show u + t ∈ Icc a u from ⟨by linarith [h3.1], by linarith [h3.2]⟩)
    rw [smul_eq_mul] at ht
    have := mul_nonneg_of_nonpos_of_nonpos (inv_lt_zero.2 h3.2).le (sub_nonpos.2 k)
    linarith
  have hu' : u ∈ Ioo a b := ⟨lt_of_le_of_ne hu.1 (Ne.symm ne1), lt_of_le_of_ne hu.2 ne2⟩
  refine ⟨u, hu', ?_⟩
  have loc : ∀ᶠ u' in 𝓝 u, f u' ≤ f u := by filter_upwards [Icc_mem_nhds hu'.1 hu'.2] with x hx using hmax hx
  have g : AnalyticAt ℝ (fun x => f x - f u) u := (ha u).sub analyticAt_const
  rcases g.eventually_eq_zero_or_eventually_ne_zero with h0 | h0
  · -- level everywhere, against the slope at `a`
    have all := AnalyticOnNhd.eqOn_zero_of_preconnected_of_eventuallyEq_zero (f := fun x => f x - f u) (U := univ) (fun x _ => (ha x).sub analyticAt_const) isPreconnected_univ (mem_univ u) h0
    have : f = fun _ => f u := funext fun x => sub_eq_zero.1 (all (mem_univ x))
    have d0 := hd a
    rw [this] at d0
    exact absurd (d0.unique (hasDerivAt_const a (f u))) h1.ne'
  · filter_upwards [loc, eventually_nhdsWithin_iff.1 h0] with x h3 h4 hne
    exact lt_of_le_of_ne h3 fun e => h4 hne (sub_eq_zero.2 e)

end Surpyval.PhOneCurveScale

#print axioms Surpyval.PhOneCurveScale.weibull_baseline
#print axioms Surpyval.PhOneCurveScale.gompertz_baseline
#print axioms Surpyval.PhOneCurveScale.loglogistic_baseline
#print axioms Surpyval.PhOneCurveScale.lognormal_baseline
#print axioms Surpyval.PhOneCurveScale.loglogistic_middle
#print axioms Surpyval.PhOneCurveScale.twoAges_peak
