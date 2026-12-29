import SurpyvalProofs.LogisticPeaksOneShape

/-!
# The curves of the best scales

Theorem 3 (b) of `docs/proofs/logistic_peaks.rst`: where the slope in `a` is 0 and the second one below 0, the zeros of the slope are one analytic curve `a(b)`, and the peaks of the log-likelihood there are those of the log-likelihood along the curve. (Part (a) is `logisticPeaks_peak_slope` in
`LogisticPeaksOneShape.lean`.)
-/

open Real Set Filter Topology
open scoped ContDiff

namespace Surpyval.LogisticPeaksCurves

open LogisticPeaksRows LogisticPeaksOneShape

set_option linter.unusedSectionVars false

variable {ι : Type*} [Fintype ι]

/-- `S(t) = 1 / (1 + e^(-t))`. -/
noncomputable def sig (t : ℝ) : ℝ := 1 / (1 + exp (-t))

lemma sig_eq (t : ℝ) : sig t = exp t / (1 + exp t) := by
  unfold sig; rw [exp_neg]; have := exp_pos t; field_simp; ring

lemma sig_mem (t : ℝ) : 0 < sig t ∧ sig t < 1 := by
  unfold sig; have := exp_pos (-t)
  exact ⟨by positivity, by rw [div_lt_one (by positivity)]; linarith⟩

/-- `P(t) = S(t) (1 - S(t))`, the slope of `S`. -/
noncomputable def bell (t : ℝ) : ℝ := sig t * (1 - sig t)

lemma bell_pos (t : ℝ) : 0 < bell t := mul_pos (sig_mem t).1 (by linarith [(sig_mem t).2])

lemma hasDeriv_sig (t : ℝ) : HasDerivAt sig (bell t) t := by
  have h1 : HasDerivAt (fun t : ℝ => 1 + exp (-t)) (-exp (-t)) t := by simpa using (hasDerivAt_neg t).exp.const_add 1
  have hp : 1 + exp (-t) ≠ 0 := by positivity
  refine ((hasDerivAt_const t (1 : ℝ)).div h1 hp).congr_deriv ?_
  unfold bell sig; field_simp; ring

lemma hasDeriv_soft' (t : ℝ) : HasDerivAt soft (sig t) t := by rw [sig_eq]; exact hasDeriv_soft t

/-- The slope in `a` with `S`. -/
lemma slope_sig (W : WholeForm ι) (b a : ℝ) : slopeA W b a = W.V - ∑ y ∈ W.A, W.c y * sig (a - b * y) := by
  unfold slopeA; congr 1
  refine Finset.sum_congr rfl fun y _ => ?_
  rw [sig_eq, exp_sub]; have := exp_pos (b * y); have := exp_pos a; field_simp; ring

/-- `ℓ_aa = - Σ c P`. -/
noncomputable def slopeAA (W : WholeForm ι) (b a : ℝ) : ℝ := -∑ y ∈ W.A, W.c y * bell (a - b * y)

/-- `ℓ_ab = Σ c y P`. -/
noncomputable def slopeAB (W : WholeForm ι) (b a : ℝ) : ℝ := ∑ y ∈ W.A, W.c y * y * bell (a - b * y)

/-- These are the slopes of the slope. -/
lemma hasFDeriv_slope (W : WholeForm ι) (q : ℝ × ℝ) :
    HasFDerivAt (fun q : ℝ × ℝ => slopeA W q.1 q.2) (slopeAB W q.1 q.2 • ContinuousLinearMap.fst ℝ ℝ ℝ + slopeAA W q.1 q.2 • ContinuousLinearMap.snd ℝ ℝ ℝ) q := by
  have e : (fun q : ℝ × ℝ => slopeA W q.1 q.2) = fun q => W.V - ∑ y ∈ W.A, W.c y * sig (q.2 - q.1 * y) := funext fun q => slope_sig W q.1 q.2
  rw [e]
  have h : ∀ y ∈ W.A, HasFDerivAt (fun q : ℝ × ℝ => W.c y * sig (q.2 - q.1 * y)) (W.c y • (bell (q.2 - q.1 * y) • (ContinuousLinearMap.snd ℝ ℝ ℝ - y • ContinuousLinearMap.fst ℝ ℝ ℝ))) q := fun y _ => by
    have h1 : HasFDerivAt (fun q : ℝ × ℝ => q.2 - q.1 * y) (ContinuousLinearMap.snd ℝ ℝ ℝ - y • ContinuousLinearMap.fst ℝ ℝ ℝ) q := hasFDerivAt_snd.sub (hasFDerivAt_fst.mul_const y)
    exact ((hasDeriv_sig _).comp_hasFDerivAt q h1).const_mul _
  refine ((HasFDerivAt.fun_sum h).const_sub W.V).congr_fderiv ?_
  ext
  · simp [slopeAB, slopeAA, Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun y _ => by ring
  · simp [slopeAB, slopeAA]

lemma continuous_sig : Continuous sig := continuous_iff_continuousAt.mpr fun t => (hasDeriv_sig t).continuousAt

lemma continuous_bell : Continuous bell := continuous_sig.mul (continuous_const.sub continuous_sig)

lemma continuous_slopeAA (W : WholeForm ι) : Continuous fun q : ℝ × ℝ => slopeAA W q.1 q.2 := by
  unfold slopeAA
  exact (continuous_finsetSum _ fun y _ => continuous_const.mul (continuous_bell.comp (g := bell) (f := fun q : ℝ × ℝ => q.2 - q.1 * y) (by fun_prop))).neg

lemma contDiff_slope (W : WholeForm ι) : ContDiff ℝ ω fun q : ℝ × ℝ => slopeA W q.1 q.2 := by
  have e : (fun q : ℝ × ℝ => slopeA W q.1 q.2) = fun q => W.V - ∑ y ∈ W.A, W.c y * sig (q.2 - q.1 * y) := funext fun q => slope_sig W q.1 q.2
  rw [e]; unfold sig
  refine contDiff_const.sub (ContDiff.sum fun y _ => contDiff_const.mul (contDiff_const.div ?_ fun q => by positivity))
  exact contDiff_const.add (contDiff_exp.comp ((contDiff_snd.sub (contDiff_fst.mul contDiff_const)).neg))

lemma near (x : ℝ) {ε : ℝ} (h : 0 < ε) : ∀ᶠ y in 𝓝 x, |y - x| < ε := by
  filter_upwards [Metric.ball_mem_nhds x h] with y hy
  rwa [Metric.mem_ball, Real.dist_eq] at hy

/-- If near `(b0, a0)` every other point is below that of a curve at its `b`, the peak is one of the curve. -/
lemma peak_iff_along {f : ℝ → ℝ → ℝ} {g : ℝ → ℝ} {b0 a0 : ℝ} (hb : 0 < b0) (gc : ContinuousAt g b0) (g0 : g b0 = a0)
    (box : ∀ᶠ q : ℝ × ℝ in 𝓝 (b0, a0), 0 < q.1 ∧ (q.2 ≠ g q.1 → f q.1 q.2 < f q.1 (g q.1))) :
    IsPeakOf (fun q : ℝ × ℝ => f q.1 q.2) (Ioi 0 ×ˢ univ) (b0, a0) ↔ IsPeakOf (fun b => f b (g b)) (Ioi 0) b0 := by
  subst g0
  constructor
  · intro h
    refine ⟨hb, ?_⟩
    have ht : Tendsto (fun b => (b, g b)) (𝓝 b0) (𝓝 (b0, g b0)) := (continuousAt_id.prodMk gc).tendsto
    filter_upwards [ht.eventually h.2] with b hq hb' hne
    exact hq ⟨hb', trivial⟩ fun e => hne (congrArg Prod.fst e)
  · intro h
    refine ⟨⟨hb, trivial⟩, ?_⟩
    filter_upwards [box, (continuous_fst.tendsto (b0, g b0)).eventually h.2] with q h2 h3 _ hne
    obtain ⟨b, a⟩ := q
    simp only at h2 h3 ⊢
    by_cases hbq : b = b0
    · subst hbq
      exact h2.2 fun e => hne (by rw [e])
    · have h4 := h3 h2.1 hbq
      by_cases hq2 : a = g b
      · rw [hq2]; exact h4
      · exact (h2.2 hq2).trans h4

variable {D : ι → AgeRow}

/-- **Theorem 3 (b)** of logistic_peaks.rst. Let the slope in `a` be 0 and the second one below 0 at `(b0, a0)`. Then near it the zeros of the slope are one curve `a(b)`, analytic, with the slope `-ℓ_ab / ℓ_aa` at `b0`, and `(b0, a0)` is a peak of the log-likelihood if and only if `b0` is a
peak of the log-likelihood along the curve. -/
theorem logisticPeaks_curve (hD : ∀ i, (D i).Legal) {b0 a0 : ℝ} (hb : 0 < b0) (h0 : slopeA (wholeOf D) b0 a0 = 0) (h1 : slopeAA (wholeOf D) b0 a0 < 0) :
    ∃ g : ℝ → ℝ, AnalyticAt ℝ g b0 ∧ g b0 = a0 ∧ HasDerivAt g (-slopeAB (wholeOf D) b0 a0 / slopeAA (wholeOf D) b0 a0) b0 ∧
      (∀ᶠ q : ℝ × ℝ in 𝓝 (b0, a0), slopeA (wholeOf D) q.1 q.2 = 0 ↔ q.2 = g q.1) ∧
      (IsPeakOf (fun q : ℝ × ℝ => ageLik D q.1 q.2) (Ioi 0 ×ˢ univ) (b0, a0) ↔ IsPeakOf (fun b => ageLik D b (g b)) (Ioi 0) b0) := by
  set W := wholeOf D with hW
  set u : ℝ × ℝ := (b0, a0) with hu
  have cdf : ContDiffAt ℝ ω (fun q : ℝ × ℝ => slopeA W q.1 q.2) u := (contDiff_slope W).contDiffAt
  have fd := (hasFDeriv_slope W u).fderiv
  have e2 : fderiv ℝ (fun q : ℝ × ℝ => slopeA W q.1 q.2) u ∘L .inr ℝ ℝ ℝ = slopeAA W b0 a0 • ContinuousLinearMap.id ℝ ℝ := by rw [fd]; ext; simp [hu]
  have e1 : fderiv ℝ (fun q : ℝ × ℝ => slopeA W q.1 q.2) u ∘L .inl ℝ ℝ ℝ = slopeAB W b0 a0 • ContinuousLinearMap.id ℝ ℝ := by rw [fd]; ext; simp [hu]
  set E : ℝ ≃L[ℝ] ℝ := ContinuousLinearEquiv.unitsEquivAut ℝ (Units.mk0 _ h1.ne) with hE
  have eE : (E : ℝ →L[ℝ] ℝ) = slopeAA W b0 a0 • ContinuousLinearMap.id ℝ ℝ := by ext; simp [hE]
  have inv : (fderiv ℝ (fun q : ℝ × ℝ => slopeA W q.1 q.2) u ∘L .inr ℝ ℝ ℝ).IsInvertible := ⟨E, by rw [e2, eE]⟩
  have hω : (ω : ℕ∞ω) ≠ 0 := by simp
  set g := cdf.implicitFunction hω inv with hg
  have g0 : g b0 = a0 := cdf.implicitFunction_apply_self hω inv
  have ga : AnalyticAt ℝ g b0 := (cdf.contDiffAt_implicitFunction hω inv).analyticAt
  have gz : ∀ᶠ q : ℝ × ℝ in 𝓝 u, slopeA W q.1 q.2 = 0 ↔ q.2 = g q.1 := by
    filter_upwards [cdf.eventually_apply_eq_iff_implicitFunction hω inv] with q hq
    rw [show slopeA W u.1 u.2 = 0 from h0] at hq
    rw [hq]; exact eq_comm
  refine ⟨g, ga, g0, ?_, gz, ?_⟩
  · have h := (cdf.hasStrictFDerivAt_implicitFunction hω inv).hasFDerivAt.hasDerivAt
    refine h.congr_deriv ?_
    rw [e1, e2, ← eE, ContinuousLinearMap.inverse_equiv]
    simp [hE]; ring
  -- in a small box every other point is below that of the curve at its `b`
  have gc : ContinuousAt g b0 := ga.continuousAt
  have box : ∀ᶠ q : ℝ × ℝ in 𝓝 u, 0 < q.1 ∧ (q.2 ≠ g q.1 → ageLik D q.1 q.2 < ageLik D q.1 (g q.1)) := by
    have n1 : ∀ᶠ q : ℝ × ℝ in 𝓝 u, slopeAA W q.1 q.2 < 0 ∧ 0 < q.1 ∧ (slopeA W q.1 q.2 = 0 ↔ q.2 = g q.1) :=
      (((continuous_slopeAA W).tendsto u).eventually (gt_mem_nhds h1)).and (((continuous_fst.tendsto u).eventually (lt_mem_nhds hb)).and gz)
    obtain ⟨ε, hε, hball⟩ := Metric.eventually_nhds_iff.mp n1
    have n2 : ∀ᶠ b in 𝓝 b0, |b - b0| < ε ∧ |g b - a0| < ε := by
      have := near b0 hε
      have h2 : ∀ᶠ x in 𝓝 (g b0), |x - a0| < ε := by rw [g0]; exact near a0 hε
      exact this.and (gc.eventually h2)
    have n3 : ∀ᶠ a in 𝓝 a0, |a - a0| < ε := near a0 hε
    filter_upwards [(continuous_fst.tendsto u).eventually n2, (continuous_snd.tendsto u).eventually n3] with q hq hq3
    obtain ⟨b, a⟩ := q
    simp only at hq hq3 ⊢
    have inb : ∀ x, |x - a0| < ε → slopeAA W b x < 0 ∧ 0 < b ∧ (slopeA W b x = 0 ↔ x = g b) := fun x hx => hball (y := (b, x)) (by
      rw [Prod.dist_eq, Real.dist_eq, Real.dist_eq]; exact max_lt hq.1 hx)
    have hbp := (inb a hq3).2.1
    refine ⟨hbp, fun hne => ?_⟩
    have hz : slopeA W b (g b) = 0 := (inb _ hq.2).2.2.mpr rfl
    have hs : ∀ x, HasDerivAt (slopeA W b) (slopeAA W b x) x := fun x => by
      have h := (hasFDeriv_slope W (b, x)).comp_hasDerivAt x ((hasDerivAt_const x b).prodMk (hasDerivAt_id x))
      refine h.congr_deriv ?_
      simp
    have hconv : Convex ℝ {x : ℝ | |x - a0| < ε} := by
      have : {x : ℝ | |x - a0| < ε} = Metric.ball a0 ε := by ext x; simp [Real.dist_eq]
      rw [this]; exact convex_ball a0 ε
    have hopen : IsOpen {x : ℝ | |x - a0| < ε} := isOpen_lt (by fun_prop) continuous_const
    have anti : StrictAntiOn (slopeA W b) {x | |x - a0| < ε} := by
      refine strictAntiOn_of_deriv_neg hconv (fun x _ => (hs x).continuousAt.continuousWithinAt) fun x hx => ?_
      rw [(hs x).deriv]; exact (inb x (interior_subset hx)).1
    have hL := hasDeriv_ageLik hD hbp
    have hoc := hconv.ordConnected
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · have hm : StrictMonoOn (ageLik D b) (Icc a (g b)) := by
        refine strictMonoOn_of_deriv_pos (convex_Icc _ _) (fun x _ => (hL x).continuousAt.continuousWithinAt) fun x hx => ?_
        rw [interior_Icc] at hx
        rw [(hL x).deriv, ← hW, ← hz]
        exact anti (hoc.out hq3 hq.2 ⟨hx.1.le, hx.2.le⟩) hq.2 hx.2
      exact hm (left_mem_Icc.mpr hlt.le) (right_mem_Icc.mpr hlt.le) hlt
    · have hm : StrictAntiOn (ageLik D b) (Icc (g b) a) := by
        refine strictAntiOn_of_deriv_neg (convex_Icc _ _) (fun x _ => (hL x).continuousAt.continuousWithinAt) fun x hx => ?_
        rw [interior_Icc] at hx
        rw [(hL x).deriv, ← hW, ← hz]
        exact anti hq.2 (hoc.out hq.2 hq3 ⟨hx.1.le, hx.2.le⟩) hx.1
      exact hm (left_mem_Icc.mpr hgt.le) (right_mem_Icc.mpr hgt.le) hgt
  exact peak_iff_along hb gc g0 box

end Surpyval.LogisticPeaksCurves

#print axioms Surpyval.LogisticPeaksCurves.logisticPeaks_curve
