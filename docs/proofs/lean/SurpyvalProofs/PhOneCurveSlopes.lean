import SurpyvalProofs.RidgeConcave

/-!
# One curve with several numbers free: its slopes

Theorem 1 (c) and (d) of `docs/proofs/ph_one_curve.rst`; (a) and (b) are `highestAt_continuous`, `isTop_iff_highCurve` and `isPeak_iff_highCurve` in `RidgeConcave.lean`. `ℓ b k` is the function, `highestAt ℓ J b` the page's `k(b)`, `highCurve ℓ J` its `ℓ*` and `curveSet ℓ I J` its `R`.

`slopeK`, `bendKK`, .. are the page's `ℓ_k`, `ℓ_kk`, ..: `bendKK ℓ q κ κ'` is the second slope along `κ` and `κ'`.
-/

open Real Set Filter Topology

namespace Surpyval.PhOneCurveSlopes

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- `ℓ_k` -/
noncomputable def slopeK (ℓ : ℝ → E → ℝ) (q : ℝ × E) : E →L[ℝ] ℝ := (fderiv ℝ (fun q : ℝ × E => ℓ q.1 q.2) q).comp (ContinuousLinearMap.inr ℝ ℝ E)
/-- `ℓ_b` -/
noncomputable def slopeB (ℓ : ℝ → E → ℝ) (q : ℝ × E) : ℝ := fderiv ℝ (fun q : ℝ × E => ℓ q.1 q.2) q (1, 0)
/-- `ℓ_kk` -/
noncomputable def bendKK (ℓ : ℝ → E → ℝ) (q : ℝ × E) : E →L[ℝ] E →L[ℝ] ℝ := (fderiv ℝ (slopeK ℓ) q).comp (ContinuousLinearMap.inr ℝ ℝ E)
/-- `ℓ_kb` -/
noncomputable def bendKB (ℓ : ℝ → E → ℝ) (q : ℝ × E) : E →L[ℝ] ℝ := fderiv ℝ (slopeK ℓ) q (1, 0)
/-- `ℓ_bk` -/
noncomputable def bendBK (ℓ : ℝ → E → ℝ) (q : ℝ × E) : E →L[ℝ] ℝ := (fderiv ℝ (slopeB ℓ) q).comp (ContinuousLinearMap.inr ℝ ℝ E)
/-- `ℓ_bb` -/
noncomputable def bendBB (ℓ : ℝ → E → ℝ) (q : ℝ × E) : ℝ := fderiv ℝ (slopeB ℓ) q (1, 0)

variable {ℓ : ℝ → E → ℝ} {I : Set ℝ} {J : Set E}

/-- The slope in `k` is 0 at the highest point. -/
lemma slopeK_highest (hJ : IsOpen J) {b : ℝ} {k : E} (hd : DifferentiableAt ℝ (fun q : ℝ × E => ℓ q.1 q.2) (b, k)) (h : Highest (ℓ b) J k) : slopeK ℓ (b, k) = 0 := by
  have line : HasFDerivAt (fun k : E => (b, k)) (ContinuousLinearMap.inr ℝ ℝ E) k := hasFDerivAt_prodMk_right b k
  have d : HasFDerivAt (ℓ b) (slopeK ℓ (b, k)) k := by
    have := hd.hasFDerivAt.comp k line; exact this
  exact IsLocalMax.hasFDerivAt_eq_zero (by filter_upwards [hJ.mem_nhds h.1] with k' hk' using h.2 k' hk') d

variable [FiniteDimensional ℝ E]

/-- The map `(b, k) ↦ (b, ℓ_k)` has an inverse near a place where `ℓ_kk` is below 0 in every direction. -/
lemma has_inverse {q : ℝ × E} (hL : ContDiffAt ℝ 2 (fun q : ℝ × E => ℓ q.1 q.2) q) (hneg : ∀ κ : E, κ ≠ 0 → bendKK ℓ q κ κ < 0) :
    ∃ (Ψ : ℝ × (E →L[ℝ] ℝ) → ℝ × E) (w : E), (∀ᶠ q' in 𝓝 q, Ψ (q'.1, slopeK ℓ q') = q') ∧ bendKK ℓ q w = -bendKB ℓ q ∧ HasDerivAt (fun b => Ψ (b, slopeK ℓ q)) (1, w) q.1 ∧
      (AnalyticAt ℝ (fun q : ℝ × E => ℓ q.1 q.2) q → AnalyticAt ℝ Ψ (q.1, slopeK ℓ q)) := by
  have cK : ContDiffAt ℝ 1 (slopeK ℓ) q := (hL.fderiv_right (m := 1) (by norm_num)).clm_comp contDiffAt_const
  have dK : HasStrictFDerivAt (slopeK ℓ) (fderiv ℝ (slopeK ℓ) q) q := cK.hasStrictFDerivAt (cK.differentiableAt one_ne_zero).hasFDerivAt one_ne_zero
  have dΦ : HasStrictFDerivAt (fun q : ℝ × E => (q.1, slopeK ℓ q)) ((ContinuousLinearMap.fst ℝ ℝ E).prod (fderiv ℝ (slopeK ℓ) q)) q := hasStrictFDerivAt_fst.prodMk dK
  set T := (ContinuousLinearMap.fst ℝ ℝ E).prod (fderiv ℝ (slopeK ℓ) q) with hT
  have split : ∀ (x : ℝ) (κ : E), fderiv ℝ (slopeK ℓ) q (x, κ) = x • bendKB ℓ q + bendKK ℓ q κ := fun x κ => by
    have : ((x, κ) : ℝ × E) = x • (1, 0) + (0, κ) := by ext <;> simp
    rw [this, map_add, map_smul]; rfl
  have inj : Function.Injective T := by
    rw [injective_iff_map_eq_zero]
    rintro ⟨x, κ⟩ h
    have h1 : x = 0 := congrArg Prod.fst h
    have h2 : fderiv ℝ (slopeK ℓ) q (x, κ) = 0 := congrArg Prod.snd h
    rw [split, h1, zero_smul, zero_add] at h2
    have : κ = 0 := by
      by_contra hne
      have := hneg κ hne; rw [h2] at this; simp at this
    rw [h1, this]; rfl
  have rank : Module.finrank ℝ (ℝ × E) = Module.finrank ℝ (ℝ × (E →L[ℝ] ℝ)) := by
    rw [Module.finrank_prod, Module.finrank_prod, ← (LinearMap.toContinuousLinearMap : (E →ₗ[ℝ] ℝ) ≃ₗ[ℝ] _).finrank_eq]
    exact congrArg _ (Subspace.dual_finrank_eq).symm
  let e : (ℝ × E) ≃L[ℝ] (ℝ × (E →L[ℝ] ℝ)) := (LinearEquiv.ofInjectiveOfFinrankEq T.toLinearMap inj rank).toContinuousLinearEquiv
  have eT : ∀ x, e x = T x := fun _ => rfl
  have eT' : (e : (ℝ × E) →L[ℝ] (ℝ × (E →L[ℝ] ℝ))) = T := ContinuousLinearMap.ext eT
  have dΦ' : HasStrictFDerivAt (fun q : ℝ × E => (q.1, slopeK ℓ q)) (e : (ℝ × E) →L[ℝ] _) q := by rw [eT']; exact dΦ
  set w := e.symm (1, 0) with hw
  have ew : T w = (1, 0) := by rw [← eT, hw, e.apply_symm_apply]
  have w1 : w.1 = 1 := congrArg Prod.fst ew
  have w2 : fderiv ℝ (slopeK ℓ) q w = 0 := congrArg Prod.snd ew
  refine ⟨dΦ'.localInverse _ _ _, w.2, dΦ'.eventually_left_inverse, ?_, ?_, fun ha => ?_⟩
  · have := split w.1 w.2
    rw [Prod.mk.eta, w2, w1, one_smul] at this
    exact eq_neg_of_add_eq_zero_right this.symm
  · have d1 := dΦ'.to_localInverse.hasFDerivAt
    have line : HasDerivAt (fun b : ℝ => (b, slopeK ℓ q)) ((1 : ℝ), (0 : E →L[ℝ] ℝ)) q.1 := (hasDerivAt_id q.1).prodMk (hasDerivAt_const _ _)
    have := d1.comp_hasDerivAt q.1 line
    refine (show HasDerivAt (fun b => dΦ'.localInverse _ _ _ (b, slopeK ℓ q)) _ q.1 from this).congr_deriv ?_
    show e.symm (1, 0) = _
    rw [← hw, ← w1]
  · have aK : AnalyticAt ℝ (slopeK ℓ) q := by
      have := ha.fderiv
      exact ((ContinuousLinearMap.compL ℝ E (ℝ × E) ℝ).flip (ContinuousLinearMap.inr ℝ ℝ E)).analyticAt _ |>.comp this
    have aΦ : AnalyticAt ℝ (fun q : ℝ × E => (q.1, slopeK ℓ q)) q := analyticAt_fst.prod aK
    exact (dΦ'.toOpenPartialHomeomorph _).analyticAt_symm' (i := e) (dΦ'.mem_toOpenPartialHomeomorph_source) aΦ dΦ'.hasFDerivAt.fderiv

/-- What is asked in Theorem 1 (c): `ℓ` has two continuous derivatives, is strictly concave in `k`, and `ℓ_kk` is negative definite. -/
structure Smooth (ℓ : ℝ → E → ℝ) (I : Set ℝ) (J : Set E) : Prop where
  openI : IsOpen I
  openJ : IsOpen J
  two : ContDiffOn ℝ 2 (fun q : ℝ × E => ℓ q.1 q.2) (I ×ˢ J)
  concave : ∀ b ∈ I, StrictConcaveOn ℝ J (ℓ b)
  neg : ∀ q ∈ I ×ˢ J, ∀ κ : E, κ ≠ 0 → bendKK ℓ q κ κ < 0

omit [FiniteDimensional ℝ E] in
lemma Smooth.at (h : Smooth ℓ I J) {b : ℝ} (hb : b ∈ curveSet ℓ I J) : (b, highestAt ℓ J b) ∈ I ×ˢ J ∧ ContDiffAt ℝ 2 (fun q : ℝ × E => ℓ q.1 q.2) (b, highestAt ℓ J b) := by
  have m : (b, highestAt ℓ J b) ∈ I ×ˢ J := ⟨hb.1, (highestAt_spec hb.2).1⟩
  exact ⟨m, h.two.contDiffAt ((h.openI.prod h.openJ).mem_nhds m)⟩

/-- Near a shape of the curve, `(b, k(b))` is a smooth function of `b`. -/
lemma Smooth.near (h : Smooth ℓ I J) {b : ℝ} (hb : b ∈ curveSet ℓ I J) : ∃ (Ψ : ℝ × (E →L[ℝ] ℝ) → ℝ × E) (w : E),
    (∀ᶠ b' in 𝓝 b, (b', highestAt ℓ J b') = Ψ (b', 0)) ∧ bendKK ℓ (b, highestAt ℓ J b) w = -bendKB ℓ (b, highestAt ℓ J b) ∧ HasDerivAt (fun b => (b, highestAt ℓ J b)) (1, w) b ∧
      (AnalyticAt ℝ (fun q : ℝ × E => ℓ q.1 q.2) (b, highestAt ℓ J b) → AnalyticAt ℝ (fun b => (b, highestAt ℓ J b)) b) := by
  have cont := h.two.continuousOn
  have zero : ∀ b' ∈ curveSet ℓ I J, slopeK ℓ (b', highestAt ℓ J b') = 0 := fun b' hb' => slopeK_highest h.openJ ((h.at hb').2.differentiableAt two_ne_zero) (highestAt_spec hb'.2)
  obtain ⟨Ψ, w, h1, h2, h3, h4⟩ := has_inverse (h.at hb).2 (h.neg _ (h.at hb).1)
  rw [zero b hb] at h3 h4
  have openR := (highestAt_continuous h.openI h.openJ cont h.concave).1
  have ev : ∀ᶠ b' in 𝓝 b, (b', highestAt ℓ J b') = Ψ (b', 0) := by
    filter_upwards [(tendsto_highestAt h.openI h.openJ cont h.concave hb).eventually h1, openR.mem_nhds hb] with b' e hb'
    rw [zero b' hb'] at e; exact e.symm
  refine ⟨Ψ, w, ev, h2, h3.congr_of_eventuallyEq ev, fun ha => ?_⟩
  have line : AnalyticAt ℝ (fun b : ℝ => (b, (0 : E →L[ℝ] ℝ))) b := analyticAt_id.prod analyticAt_const
  exact ((h4 ha).comp_of_eq line rfl).congr (ev.mono fun _ h => h.symm)

/-- **Theorem 1 (c)** of ph_one_curve.rst. On `R` the slope of `ℓ*` is `ℓ_b`, and its second slope `ℓ_bb - ℓ_bk ℓ_kk⁻¹ ℓ_kb`: here `w` is the slope of `k(b)`, with `ℓ_kk w = -ℓ_kb`. -/
theorem curve_slopes (h : Smooth ℓ I J) {b : ℝ} (hb : b ∈ curveSet ℓ I J) : ∃ w : E, bendKK ℓ (b, highestAt ℓ J b) w = -bendKB ℓ (b, highestAt ℓ J b) ∧ HasDerivAt (highestAt ℓ J) w b ∧
    HasDerivAt (highCurve ℓ J) (slopeB ℓ (b, highestAt ℓ J b)) b ∧ HasDerivAt (deriv (highCurve ℓ J)) (bendBB ℓ (b, highestAt ℓ J b) + bendBK ℓ (b, highestAt ℓ J b) w) b := by
  have first : ∀ b ∈ curveSet ℓ I J, HasDerivAt (highCurve ℓ J) (slopeB ℓ (b, highestAt ℓ J b)) b := fun b hb => by
    obtain ⟨Ψ, w, -, -, d, -⟩ := h.near hb
    have dL := ((h.at hb).2.differentiableAt two_ne_zero).hasFDerivAt
    have := dL.comp_hasDerivAt b d
    refine (show HasDerivAt (highCurve ℓ J) _ b from this).congr_deriv ?_
    have z := slopeK_highest h.openJ ((h.at hb).2.differentiableAt two_ne_zero) (highestAt_spec hb.2)
    have : ((1 : ℝ), w) = (1, 0) + ContinuousLinearMap.inr ℝ ℝ E w := by ext <;> simp
    rw [this, map_add]
    have : fderiv ℝ (fun q : ℝ × E => ℓ q.1 q.2) (b, highestAt ℓ J b) (ContinuousLinearMap.inr ℝ ℝ E w) = slopeK ℓ (b, highestAt ℓ J b) w := rfl
    rw [this, z]; simp [slopeB]
  obtain ⟨Ψ, w, -, hw, d, -⟩ := h.near hb
  have dk : HasDerivAt (highestAt ℓ J) w b := by
    have := (hasFDerivAt_snd (𝕜 := ℝ) (p := (b, highestAt ℓ J b))).comp_hasDerivAt b d; exact this
  refine ⟨w, hw, dk, first b hb, ?_⟩
  have openR := (highestAt_continuous h.openI h.openJ h.two.continuousOn h.concave).1
  have e : deriv (highCurve ℓ J) =ᶠ[𝓝 b] fun b => slopeB ℓ (b, highestAt ℓ J b) := by filter_upwards [openR.mem_nhds hb] with b' hb' using (first b' hb').deriv
  have cB : ContDiffAt ℝ 1 (slopeB ℓ) (b, highestAt ℓ J b) := ((h.at hb).2.fderiv_right (m := 1) (by norm_num)).clm_apply contDiffAt_const
  have dB := (cB.differentiableAt one_ne_zero).hasFDerivAt.comp_hasDerivAt b d
  refine ((show HasDerivAt (fun b => slopeB ℓ (b, highestAt ℓ J b)) _ b from dB).congr_deriv ?_).congr_of_eventuallyEq e
  have : ((1 : ℝ), w) = (1, 0) + ContinuousLinearMap.inr ℝ ℝ E w := by ext <;> simp
  rw [this, map_add]; rfl

/-- **Theorem 1 (c)**, its last words: the points at which every slope of `ℓ` is 0 are one to one with the zeros of the slope of `ℓ*`. -/
theorem flat_points (h : Smooth ℓ I J) : BijOn Prod.fst {q | q ∈ I ×ˢ J ∧ fderiv ℝ (fun q : ℝ × E => ℓ q.1 q.2) q = 0} {b | b ∈ curveSet ℓ I J ∧ deriv (highCurve ℓ J) b = 0} := by
  -- a flat point is the highest at its `b`
  have top : ∀ q ∈ I ×ˢ J, fderiv ℝ (fun q : ℝ × E => ℓ q.1 q.2) q = 0 → Highest (ℓ q.1) J q.2 := fun q hq h0 => by
    have dL := (h.two.contDiffAt ((h.openI.prod h.openJ).mem_nhds hq)).differentiableAt two_ne_zero
    have d : HasFDerivAt (ℓ q.1) (0 : E →L[ℝ] ℝ) q.2 := by
      have := dL.hasFDerivAt; rw [h0] at this
      have line : HasFDerivAt (fun k : E => (q.1, k)) (ContinuousLinearMap.inr ℝ ℝ E) q.2 := hasFDerivAt_prodMk_right q.1 q.2
      have := HasFDerivAt.comp q.2 (g := fun q : ℝ × E => ℓ q.1 q.2) (f := fun k : E => (q.1, k)) this line
      rw [ContinuousLinearMap.zero_comp] at this; exact this
    have conv := (h.concave q.1 hq.1).concaveOn
    refine ⟨hq.2, fun k' hk' => ?_⟩
    -- along the segment the slope is 0 at the start
    have dl : HasDerivAt (fun t : ℝ => ℓ q.1 (q.2 + t • (k' - q.2))) 0 0 := by
      have l1 : HasDerivAt (fun t : ℝ => q.2 + t • (k' - q.2)) (k' - q.2) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (k' - q.2)).const_add q.2
      have := HasFDerivAt.comp_hasDerivAt_of_eq (0 : ℝ) d l1 (by simp)
      rw [show (0 : E →L[ℝ] ℝ) (k' - q.2) = 0 from rfl] at this; exact this
    by_contra hno
    push Not at hno
    have up : ∀ t ∈ Ioo (0 : ℝ) 1, ℓ q.1 k' - ℓ q.1 q.2 ≤ t⁻¹ • (ℓ q.1 (q.2 + (0 + t) • (k' - q.2)) - ℓ q.1 (q.2 + (0 : ℝ) • (k' - q.2))) := fun t ht => by
      have := conv.2 hq.2 hk' (show 0 ≤ 1 - t by linarith [ht.2]) ht.1.le (by ring)
      have e : (1 - t) • q.2 + t • k' = q.2 + (0 + t) • (k' - q.2) := by module
      rw [e] at this
      simp only [smul_eq_mul] at this
      rw [zero_smul, add_zero, smul_eq_mul, inv_mul_eq_div, le_div_iff₀ ht.1]; linarith
    have lim := dl.tendsto_slope_zero_right
    have := ge_of_tendsto lim (by filter_upwards [Ioo_mem_nhdsGT zero_lt_one] with t ht using up t ht)
    linarith
  refine ⟨fun q ⟨hq, h0⟩ => ?_, fun q ⟨hq, h0⟩ q' ⟨hq', h0'⟩ e => ?_, fun b ⟨hb, h0⟩ => ?_⟩
  · have hR : q.1 ∈ curveSet ℓ I J := ⟨hq.1, q.2, top q hq h0⟩
    have e : highestAt ℓ J q.1 = q.2 := (top q hq h0).unique (h.concave q.1 hq.1) (highestAt_spec hR.2)
    obtain ⟨w, -, -, d, -⟩ := curve_slopes h hR
    exact ⟨hR, by rw [d.deriv, e, slopeB, Prod.mk.eta, h0]; rfl⟩
  · have a := top q hq h0; have b := top q' hq' h0'
    have e : q.1 = q'.1 := e
    rw [← e] at b
    exact Prod.ext e ((a.unique (h.concave q.1 hq.1) b).symm)
  · have hs := h.at hb
    obtain ⟨w, -, -, d, -⟩ := curve_slopes h hb
    rw [d.deriv] at h0
    refine ⟨(b, highestAt ℓ J b), ⟨hs.1, ?_⟩, rfl⟩
    have z := slopeK_highest h.openJ (hs.2.differentiableAt two_ne_zero) (highestAt_spec hb.2)
    refine ContinuousLinearMap.ext fun ⟨x, κ⟩ => ?_
    have : ((x, κ) : ℝ × E) = x • (1, 0) + ContinuousLinearMap.inr ℝ ℝ E κ := by ext <;> simp
    rw [this, map_add, map_smul]
    have e1 : fderiv ℝ (fun q : ℝ × E => ℓ q.1 q.2) (b, highestAt ℓ J b) (1, 0) = 0 := h0
    have e2 : fderiv ℝ (fun q : ℝ × E => ℓ q.1 q.2) (b, highestAt ℓ J b) (ContinuousLinearMap.inr ℝ ℝ E κ) = 0 := by
      have := congrArg (fun T : E →L[ℝ] ℝ => T κ) z; exact this
    rw [e1, e2]; simp

/-- **Theorem 1 (d)** of ph_one_curve.rst: if `ℓ` is analytic as well, so are `k(b)` and `ℓ*` on `R`; and on a stretch of `R` on which `ℓ*` is not level every top of `ℓ*` is a peak, and so is every top of `ℓ`. -/
theorem curve_analytic (h : Smooth ℓ I J) (ha : AnalyticOnNhd ℝ (fun q : ℝ × E => ℓ q.1 q.2) (I ×ˢ J)) :
    AnalyticOnNhd ℝ (highestAt ℓ J) (curveSet ℓ I J) ∧ AnalyticOnNhd ℝ (highCurve ℓ J) (curveSet ℓ I J) ∧
    ∀ S ⊆ curveSet ℓ I J, IsPreconnected S → IsOpen S → (¬∃ c, ∀ b ∈ S, highCurve ℓ J b = c) →
      (∀ b ∈ S, IsTopOf (highCurve ℓ J) (curveSet ℓ I J) b → IsPeakOf (highCurve ℓ J) (curveSet ℓ I J) b) ∧
      ∀ b ∈ S, ∀ k, IsTopOf (fun q : ℝ × E => ℓ q.1 q.2) (I ×ˢ J) (b, k) → IsPeakOf (fun q : ℝ × E => ℓ q.1 q.2) (I ×ˢ J) (b, k) := by
  have both : ∀ b ∈ curveSet ℓ I J, AnalyticAt ℝ (fun b => (b, highestAt ℓ J b)) b := fun b hb => by
    obtain ⟨Ψ, w, -, -, -, a⟩ := h.near hb; exact a (ha _ (h.at hb).1)
  have aC : AnalyticOnNhd ℝ (highCurve ℓ J) (curveSet ℓ I J) := fun b hb => (ha _ (h.at hb).1).comp_of_eq (both b hb) rfl
  refine ⟨fun b hb => analyticAt_snd.comp_of_eq (both b hb) rfl, aC, fun S hS hconn hopen hlevel => ?_⟩
  have peak : ∀ b ∈ S, IsTopOf (highCurve ℓ J) (curveSet ℓ I J) b → IsPeakOf (highCurve ℓ J) (curveSet ℓ I J) b := fun b hb ht => by
    refine ⟨ht.1, ?_⟩
    have g : AnalyticAt ℝ (fun x => highCurve ℓ J x - highCurve ℓ J b) b := (aC b (hS hb)).sub analyticAt_const
    rcases g.eventually_eq_zero_or_eventually_ne_zero with h0 | h0
    · refine absurd ⟨highCurve ℓ J b, fun x hx => ?_⟩ hlevel
      have := AnalyticOnNhd.eqOn_zero_of_preconnected_of_eventuallyEq_zero (f := fun x => highCurve ℓ J x - highCurve ℓ J b) (U := S) (fun x hx => (aC x (hS hx)).sub analyticAt_const) hconn hb h0 hx
      exact sub_eq_zero.1 this
    · have h0' := eventually_nhdsWithin_iff.1 h0
      filter_upwards [ht.2, h0'] with y h1 h2 hy hne
      exact lt_of_le_of_ne (h1 hy) fun e => h2 hne (sub_eq_zero.2 e)
  refine ⟨peak, fun b hb k ht => ?_⟩
  obtain ⟨h1, h2, h3⟩ := (isTop_iff_highCurve h.openI h.openJ h.two.continuousOn h.concave).1 ht
  exact (isPeak_iff_highCurve h.openI h.openJ h.two.continuousOn h.concave).2 ⟨h1, h2, peak b hb h3⟩

end Surpyval.PhOneCurveSlopes

#print axioms Surpyval.PhOneCurveSlopes.curve_slopes
#print axioms Surpyval.PhOneCurveSlopes.flat_points
#print axioms Surpyval.PhOneCurveSlopes.curve_analytic
