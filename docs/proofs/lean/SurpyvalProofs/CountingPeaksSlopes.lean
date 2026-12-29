import SurpyvalProofs.Ridge
import SurpyvalProofs.SolvedManyPeaksBend

/-!
# The slopes of the ridge, and when a top is a peak

Theorem 1 (c) and (d) of `docs/proofs/counting_peaks.rst`, for any function `ℓ b a` of two numbers with (H) (`HasRidge` of `Ridge.lean`, where (a) and (b) are). `inShape` is the slope in `b` and `inRate` that in `a`.

* `ridge_slopes`: (c), with two continuous derivatives and `ℓ_aa < 0` wherever `ℓ_a = 0`: the slope of the best `a`, and the first and second slope of the curve `ℓ*`.
* `flat_points_bijOn`: (c), its last claim: the points at which both slopes are 0 are one to one with the zeros of the slope of the curve.
* `ridge_analytic`, `level_or_peaks`: (d), for an analytic `ℓ`.
-/

open Set Filter Topology

namespace Surpyval.CountingPeaksSlopes

open SolvedManyPeaksBend

variable {ℓ : ℝ → ℝ → ℝ} {I J : Set ℝ}

/-- `ℓ` as a function of a point. -/
def both (ℓ : ℝ → ℝ → ℝ) (q : ℝ × ℝ) : ℝ := ℓ q.1 q.2

/-- The slope in `a` is 0 at the best `a`. -/
lemma rate_zero (hJ : IsOpen J) {b : ℝ} (hb : b ∈ ridgeSet ℓ I J) (hd : DifferentiableAt ℝ (both ℓ) (b, bestAt ℓ J b)) : inRate (both ℓ) (b, bestAt ℓ J b) = 0 := by
  have hr := ridge_spec hb.2
  have top : IsLocalMax (fun a => both ℓ (b, a)) (bestAt ℓ J b) := by
    filter_upwards [hJ.mem_nhds hr.1] with a ha using hr.le ha
  exact top.hasDerivAt_eq_zero (hd.hasFDerivAt.comp_hasDerivAt _ ((hasDerivAt_const _ b).prodMk (hasDerivAt_id _)))

/-- The best `a` is as smooth as the slope in `a`, by the theorem on implicit functions, and has the slope `- ℓ_ab / ℓ_aa`. -/
lemma best_smooth (hI : IsOpen I) (hJ : IsOpen J) (hc : ContinuousOn (both ℓ) (I ×ˢ J)) (H : HasRidge ℓ I J) {b : ℝ} (hb : b ∈ ridgeSet ℓ I J)
    {n : WithTop ℕ∞} (hn : n ≠ 0) (hs : ContDiffAt ℝ n (inRate (both ℓ)) (b, bestAt ℓ J b)) (hd : ∀ q ∈ I ×ˢ J, DifferentiableAt ℝ (both ℓ) q)
    (hbend : inRate (inRate (both ℓ)) (b, bestAt ℓ J b) ≠ 0) :
    ContDiffAt ℝ n (bestAt ℓ J) b ∧ HasDerivAt (bestAt ℓ J) (-inShape (inRate (both ℓ)) (b, bestAt ℓ J b) / inRate (inRate (both ℓ)) (b, bestAt ℓ J b)) b := by
  set u : ℝ × ℝ := (b, bestAt ℓ J b) with hu
  set B := inRate (inRate (both ℓ)) u with hB
  have comp : fderiv ℝ (inRate (both ℓ)) u ∘L .inr ℝ ℝ ℝ = (ContinuousLinearEquiv.unitsEquivAut ℝ (Units.mk0 B hbend) : ℝ →L[ℝ] ℝ) := by
    ext
    simp [hB, inRate]
  have inv : (fderiv ℝ (inRate (both ℓ)) u ∘L .inr ℝ ℝ ℝ).IsInvertible := ⟨_, comp.symm⟩
  have mem : ∀ b' ∈ ridgeSet ℓ I J, (b', bestAt ℓ J b') ∈ I ×ˢ J := fun b' hb' => ⟨hb'.1, (ridge_spec hb'.2).1⟩
  have zero : ∀ b' ∈ ridgeSet ℓ I J, inRate (both ℓ) (b', bestAt ℓ J b') = 0 := fun b' hb' => rate_zero hJ hb' (hd _ (mem b' hb'))
  have open' := (ridge_continuous hI hJ hc H).1.mem_nhds hb
  -- near `b` the best `a` is the implicit function
  have same : bestAt ℓ J =ᶠ[𝓝 b] hs.implicitFunction hn inv := by
    have way := tendsto_ridge hI hJ hc H hb
    filter_upwards [way.eventually (hs.eventually_apply_eq_iff_implicitFunction hn inv), open'] with b' h₁ h₂
    exact (h₁.mp (by rw [zero b' h₂, zero b hb])).symm
  refine ⟨(hs.contDiffAt_implicitFunction hn inv).congr_of_eventuallyEq same, ?_⟩
  have hdiff : HasDerivAt (bestAt ℓ J) (deriv (bestAt ℓ J) b) b :=
    (((hs.contDiffAt_implicitFunction hn inv).congr_of_eventuallyEq same).differentiableAt hn).hasDerivAt
  -- its slope, from `ℓ_a = 0` along it
  have along : HasDerivAt (fun b => inRate (both ℓ) (b, bestAt ℓ J b)) (fderiv ℝ (inRate (both ℓ)) u (1, deriv (bestAt ℓ J) b)) b :=
    HasFDerivAt.comp_hasDerivAt (f := fun b => (b, bestAt ℓ J b)) (l := inRate (both ℓ)) b (hs.differentiableAt hn).hasFDerivAt ((hasDerivAt_id b).prodMk hdiff)
  have none : HasDerivAt (fun b => inRate (both ℓ) (b, bestAt ℓ J b)) 0 b :=
    (hasDerivAt_const b (0:ℝ)).congr_of_eventuallyEq (mem_of_superset open' fun b' h' => zero b' h')
  have e := along.unique none
  have split : fderiv ℝ (inRate (both ℓ)) u (1, deriv (bestAt ℓ J) b) = inShape (inRate (both ℓ)) u + deriv (bestAt ℓ J) b * B := by
    rw [show ((1:ℝ), deriv (bestAt ℓ J) b) = (1, 0) + (deriv (bestAt ℓ J) b) • ((0:ℝ), (1:ℝ)) by simp, map_add, map_smul]; rfl
  rw [split] at e
  have : deriv (bestAt ℓ J) b = -inShape (inRate (both ℓ)) u / B := by rw [eq_div_iff hbend]; linarith
  rwa [this] at hdiff

/-- The two mixed slopes are the same. -/
lemma mixed (hs : ContDiffAt ℝ 2 (both ℓ) q) : inRate (inShape (both ℓ)) q = inShape (inRate (both ℓ)) q := by
  have sym := hs.isSymmSndFDerivAt (by simp)
  have d : DifferentiableAt ℝ (fderiv ℝ (both ℓ)) q := (hs.fderiv_right (m := 1) (by norm_num)).differentiableAt one_ne_zero
  have part : ∀ v w : ℝ × ℝ, fderiv ℝ (fun q => fderiv ℝ (both ℓ) q v) q w = fderiv ℝ (fderiv ℝ (both ℓ)) q w v := fun v w => by
    rw [fderiv_clm_apply d (differentiableAt_const v)]; simp
  unfold inRate inShape
  rw [part, part]
  exact sym _ _

/-- **Theorem 1 (c)** of counting_peaks.rst: with two continuous derivatives and `ℓ_aa < 0` wherever `ℓ_a = 0`, on `R` the best `a` has the slope `- ℓ_ab / ℓ_aa`, and the curve the slope `ℓ_b` and the second
slope `ℓ_bb - ℓ_ab ^ 2 / ℓ_aa`, all at `(b, a(b))`. -/
theorem ridge_slopes (hI : IsOpen I) (hJ : IsOpen J) (h2 : ContDiffOn ℝ 2 (both ℓ) (I ×ˢ J)) (H : HasRidge ℓ I J)
    (hbend : ∀ q ∈ I ×ˢ J, inRate (both ℓ) q = 0 → inRate (inRate (both ℓ)) q < 0) {b : ℝ} (hb : b ∈ ridgeSet ℓ I J) :
    HasDerivAt (bestAt ℓ J) (-inShape (inRate (both ℓ)) (b, bestAt ℓ J b) / inRate (inRate (both ℓ)) (b, bestAt ℓ J b)) b ∧
    HasDerivAt (curve ℓ J) (inShape (both ℓ) (b, bestAt ℓ J b)) b ∧
    HasDerivAt (deriv (curve ℓ J)) (inShape (inShape (both ℓ)) (b, bestAt ℓ J b) -
      inShape (inRate (both ℓ)) (b, bestAt ℓ J b) ^ 2 / inRate (inRate (both ℓ)) (b, bestAt ℓ J b)) b := by
  have hO : IsOpen (I ×ˢ J) := hI.prod hJ
  have h2' : ContDiffOn ℝ ((1:ℕ) + 1) (both ℓ) (I ×ˢ J) := by simpa [one_add_one_eq_two] using h2
  have at' : ∀ q ∈ I ×ˢ J, ContDiffAt ℝ 2 (both ℓ) q := fun q hq => h2.contDiffAt (hO.mem_nhds hq)
  have hd : ∀ q ∈ I ×ˢ J, DifferentiableAt ℝ (both ℓ) q := fun q hq => (at' q hq).differentiableAt two_ne_zero
  have mem : ∀ b' ∈ ridgeSet ℓ I J, (b', bestAt ℓ J b') ∈ I ×ˢ J := fun b' hb' => ⟨hb'.1, (ridge_spec hb'.2).1⟩
  have bend : ∀ b' ∈ ridgeSet ℓ I J, inRate (inRate (both ℓ)) (b', bestAt ℓ J b') < 0 := fun b' hb' => hbend _ (mem b' hb') (rate_zero hJ hb' (hd _ (mem b' hb')))
  have sR : ContDiffOn ℝ 1 (inRate (both ℓ)) (I ×ˢ J) := by simpa using inRate_smooth hO h2'
  have sS : ContDiffOn ℝ 1 (inShape (both ℓ)) (I ×ˢ J) := by simpa using inShape_smooth hO h2'
  have best := fun b' hb' => best_smooth hI hJ h2.continuousOn H hb' (n := 1) one_ne_zero (sR.contDiffAt (hO.mem_nhds (mem b' hb'))) hd (bend b' hb').ne
  have first : ∀ b' ∈ ridgeSet ℓ I J, HasDerivAt (curve ℓ J) (inShape (both ℓ) (b', bestAt ℓ J b')) b' := fun b' hb' => by
    have := HasFDerivAt.comp_hasDerivAt b' (hd _ (mem b' hb')).hasFDerivAt ((hasDerivAt_id b').prodMk (best b' hb').2)
    refine this.congr_deriv ?_
    set t := -inShape (inRate (both ℓ)) (b', bestAt ℓ J b') / inRate (inRate (both ℓ)) (b', bestAt ℓ J b')
    rw [show ((1:ℝ), t) = (1, 0) + t • ((0:ℝ), (1:ℝ)) by simp, map_add, map_smul]
    have : fderiv ℝ (both ℓ) (b', bestAt ℓ J b') (0, 1) = 0 := rate_zero hJ hb' (hd _ (mem b' hb'))
    rw [this, smul_zero, add_zero]; rfl
  refine ⟨(best b hb).2, first b hb, ?_⟩
  have open' := (ridge_continuous hI hJ h2.continuousOn H).1.mem_nhds hb
  have dS := ((sS.contDiffAt (hO.mem_nhds (mem b hb))).differentiableAt one_ne_zero).hasFDerivAt
  have := HasFDerivAt.comp_hasDerivAt b dS ((hasDerivAt_id b).prodMk (best b hb).2)
  refine (this.congr_of_eventuallyEq (mem_of_superset open' fun b' h' => (first b' h').deriv)).congr_deriv ?_
  have mix := mixed (at' _ (mem b hb))
  set A := inShape (inRate (both ℓ)) (b, bestAt ℓ J b)
  set B := inRate (inRate (both ℓ)) (b, bestAt ℓ J b)
  rw [show ((1:ℝ), -A / B) = (1, 0) + (-A / B) • ((0:ℝ), (1:ℝ)) by simp, map_add, map_smul]
  change inShape (inShape (both ℓ)) _ + (-A / B) • inRate (inShape (both ℓ)) _ = _
  rw [mix, smul_eq_mul]; ring

/-- A point with `ℓ_a = 0` is on the ridge. -/
lemma flat_on_ridge (hJ : IsOpen J) (H : HasRidge ℓ I J) {b a : ℝ} (hq : (b, a) ∈ I ×ˢ J) (h2 : ContDiffAt ℝ 2 (both ℓ) (b, a)) (h0 : inRate (both ℓ) (b, a) = 0)
    (hbend : inRate (inRate (both ℓ)) (b, a) < 0) : b ∈ ridgeSet ℓ I J ∧ a = bestAt ℓ J b := by
  -- it is a strict top in `a`
  have near : ∀ᶠ x in 𝓝 a, DifferentiableAt ℝ (both ℓ) (b, x) := by
    have : ∀ᶠ q in 𝓝 (b, a), ContDiffAt ℝ 2 (both ℓ) q := h2.eventually (by simp)
    exact ((Continuous.prodMk_right b).tendsto a).eventually (this.mono fun q hq => hq.differentiableAt two_ne_zero)
  have dir : HasDerivAt (fun x => ((b, x) : ℝ × ℝ)) (0, 1) a := (hasDerivAt_const a b).prodMk (hasDerivAt_id a)
  have d1 : ∀ᶠ x in 𝓝 a, HasDerivAt (fun x => ℓ b x) (inRate (both ℓ) (b, x)) x := near.mono fun x hx => hx.hasFDerivAt.comp_hasDerivAt x ((hasDerivAt_const x b).prodMk (hasDerivAt_id x))
  have dR : DifferentiableAt ℝ (inRate (both ℓ)) (b, a) :=
    ((h2.fderiv_right (m := 1) (by norm_num)).differentiableAt one_ne_zero).clm_apply (differentiableAt_const _)
  have d2 : HasDerivAt (fun x => inRate (both ℓ) (b, x)) (inRate (inRate (both ℓ)) (b, a)) a := dR.hasFDerivAt.comp_hasDerivAt a dir
  have signs : ∀ᶠ x in 𝓝[≠] a, inRate (both ℓ) (b, x) / (x - a) < 0 := by
    have := hasDerivAt_iff_tendsto_slope.mp d2
    rw [slope_fun_def_field] at this
    simpa [h0] using this.eventually (gt_mem_nhds hbend)
  rw [eventually_nhdsWithin_iff] at signs
  obtain ⟨r, hr, hall⟩ := Metric.eventually_nhds_iff.mp (d1.and (signs.and (hJ.mem_nhds hq.2)))
  have inb : ∀ {x}, |x - a| < r → _ := fun {x} hx => hall (y := x) (by rwa [Real.dist_eq])
  have up : StrictMonoOn (ℓ b) (Icc (a - r / 2) a) := by
    refine strictMonoOn_of_deriv_pos (convex_Icc _ _) (fun x hx => (inb (abs_lt.mpr ⟨by linarith [hx.1], by linarith [hx.2]⟩)).1.continuousAt.continuousWithinAt) fun x hx => ?_
    rw [interior_Icc] at hx
    obtain ⟨g1, g2, -⟩ := inb (x := x) (abs_lt.mpr ⟨by linarith [hx.1], by linarith [hx.2]⟩)
    rw [g1.deriv]
    exact (div_neg_iff.mp (g2 hx.2.ne)).resolve_right (fun c => by linarith [c.2, hx.2]) |>.1
  have down : StrictAntiOn (ℓ b) (Icc a (a + r / 2)) := by
    refine strictAntiOn_of_deriv_neg (convex_Icc _ _) (fun x hx => (inb (abs_lt.mpr ⟨by linarith [hx.1], by linarith [hx.2]⟩)).1.continuousAt.continuousWithinAt) fun x hx => ?_
    rw [interior_Icc] at hx
    obtain ⟨g1, g2, -⟩ := inb (x := x) (abs_lt.mpr ⟨by linarith [hx.1], by linarith [hx.2]⟩)
    rw [g1.deriv]
    exact (div_neg_iff.mp (g2 hx.1.ne')).resolve_left (fun c => by linarith [c.2, hx.1]) |>.1
  have inJ : ∀ x, |x - a| < r → x ∈ J := fun x hx => (inb hx).2.2
  have l0 : a - r / 2 ∈ J := inJ _ (abs_lt.mpr ⟨by linarith, by linarith⟩)
  have r0 : a + r / 2 ∈ J := inJ _ (abs_lt.mpr ⟨by linarith, by linarith⟩)
  have left := up ⟨le_rfl, by linarith⟩ ⟨by linarith, le_rfl⟩ (show a - r / 2 < a by linarith)
  have right := down ⟨le_rfl, by linarith⟩ ⟨by linarith, le_rfl⟩ (show a < a + r / 2 by linarith)
  rcases H b hq.1 with h | h | h
  · refine ⟨⟨hq.1, h⟩, ?_⟩
    have s := ridge_spec h
    set t := bestAt ℓ J b
    rcases lt_trichotomy a t with c | c | c
    · -- else it still rises after `a`
      have e : min t (a + r / 2) ∈ J := by rcases min_choice t (a + r / 2) with e | e <;> rw [e]; exacts [s.1, r0]
      have m1 := s.2.1 ⟨hq.2, c.le⟩ ⟨e, mem_Iic.mpr (min_le_left _ _)⟩ (lt_min c (by linarith))
      have m2 := down ⟨le_rfl, by linarith⟩ ⟨(lt_min c (by linarith)).le, min_le_right _ _⟩ (lt_min c (by linarith))
      exact absurd m1 (lt_asymm m2)
    · exact c
    · have e : max t (a - r / 2) ∈ J := by rcases max_choice t (a - r / 2) with e | e <;> rw [e]; exacts [s.1, l0]
      have m1 := s.2.2 ⟨e, mem_Ici.mpr (le_max_left _ _)⟩ ⟨hq.2, c.le⟩ (max_lt c (by linarith))
      have m2 := up ⟨le_max_right _ _, (max_lt c (by linarith)).le⟩ ⟨by linarith, le_rfl⟩ (max_lt c (by linarith))
      exact absurd m1 (lt_asymm m2)
  · exact absurd (h hq.2 r0 (by linarith)) (lt_asymm right)
  · exact absurd (h l0 hq.2 (by linarith)) (lt_asymm left)

/-- **Theorem 1 (c)** of counting_peaks.rst, its last claim: the points at which both slopes of `ℓ` are 0 are one to one with the zeros of the slope of the curve. -/
theorem flat_points_bijOn (hI : IsOpen I) (hJ : IsOpen J) (h2 : ContDiffOn ℝ 2 (both ℓ) (I ×ˢ J)) (H : HasRidge ℓ I J)
    (hbend : ∀ q ∈ I ×ˢ J, inRate (both ℓ) q = 0 → inRate (inRate (both ℓ)) q < 0) :
    BijOn Prod.fst {q ∈ I ×ˢ J | inShape (both ℓ) q = 0 ∧ inRate (both ℓ) q = 0} {b ∈ ridgeSet ℓ I J | deriv (curve ℓ J) b = 0} := by
  have hO : IsOpen (I ×ˢ J) := hI.prod hJ
  have at' : ∀ q ∈ I ×ˢ J, ContDiffAt ℝ 2 (both ℓ) q := fun q hq => h2.contDiffAt (hO.mem_nhds hq)
  have on := fun (q : ℝ × ℝ) (hq : q ∈ I ×ˢ J) (h0 : inRate (both ℓ) q = 0) => flat_on_ridge hJ H (b := q.1) (a := q.2) hq (at' q hq) h0 (hbend q hq h0)
  refine ⟨?_, ?_, ?_⟩
  · rintro q ⟨hq, h1, h0⟩
    obtain ⟨hb, e⟩ := on q hq h0
    refine ⟨hb, ?_⟩
    rw [(ridge_slopes hI hJ h2 H hbend hb).2.1.deriv, ← e]; exact h1
  · rintro q ⟨hq, -, h0⟩ q' ⟨hq', -, h0'⟩ e
    refine Prod.ext e ?_
    rw [(on q hq h0).2, (on q' hq' h0').2]; exact congrArg _ e
  · rintro b ⟨hb, h1⟩
    have m : (b, bestAt ℓ J b) ∈ I ×ˢ J := ⟨hb.1, (ridge_spec hb.2).1⟩
    refine ⟨(b, bestAt ℓ J b), ⟨m, ?_, rate_zero hJ hb ((at' _ m).differentiableAt two_ne_zero)⟩, rfl⟩
    rw [← (ridge_slopes hI hJ h2 H hbend hb).2.1.deriv]; exact h1

/-- **Theorem 1 (d)** of counting_peaks.rst, its first step: where `ℓ` is analytic, so are the best `a` and the curve, on `R`. -/
theorem ridge_analytic (hI : IsOpen I) (hJ : IsOpen J) (ha : AnalyticOnNhd ℝ (both ℓ) (I ×ˢ J)) (H : HasRidge ℓ I J)
    (hbend : ∀ q ∈ I ×ˢ J, inRate (both ℓ) q = 0 → inRate (inRate (both ℓ)) q < 0) :
    AnalyticOnNhd ℝ (bestAt ℓ J) (ridgeSet ℓ I J) ∧ AnalyticOnNhd ℝ (curve ℓ J) (ridgeSet ℓ I J) := by
  have hd : ∀ q ∈ I ×ˢ J, DifferentiableAt ℝ (both ℓ) q := fun q hq => (ha q hq).differentiableAt
  have mem : ∀ b' ∈ ridgeSet ℓ I J, (b', bestAt ℓ J b') ∈ I ×ˢ J := fun b' hb' => ⟨hb'.1, (ridge_spec hb'.2).1⟩
  have aR : ∀ q ∈ I ×ˢ J, AnalyticAt ℝ (inRate (both ℓ)) q := fun q hq => by
    have h₁ : AnalyticAt ℝ (fderiv ℝ (both ℓ)) q := (ha q hq).fderiv
    exact ((ContinuousLinearMap.apply ℝ ℝ ((0:ℝ), (1:ℝ))).analyticAt _).comp h₁
  have first : AnalyticOnNhd ℝ (bestAt ℓ J) (ridgeSet ℓ I J) := fun b hb => by
    have := (best_smooth hI hJ ha.continuousOn H hb (n := ⊤) (by simp) (aR _ (mem b hb)).contDiffAt hd (hbend _ (mem b hb) (rate_zero hJ hb (hd _ (mem b hb)))).ne).1
    exact this.analyticAt
  exact ⟨first, fun b hb => AnalyticAt.comp (g := both ℓ) (f := fun b => (b, bestAt ℓ J b)) (ha _ (mem b hb)) (analyticAt_id.prod (first b hb))⟩

/-- **Theorem 1 (d)** of counting_peaks.rst: if `ℓ` is analytic as well, on each stretch `S` of `R` the curve is either level or level on no piece, and in the second case every top of `ℓ` over that stretch is a peak. -/
theorem level_or_peaks (hI : IsOpen I) (hJ : IsOpen J) (ha : AnalyticOnNhd ℝ (both ℓ) (I ×ˢ J)) (H : HasRidge ℓ I J)
    (hbend : ∀ q ∈ I ×ˢ J, inRate (both ℓ) q = 0 → inRate (inRate (both ℓ)) q < 0) {S : Set ℝ} (hS : IsPreconnected S) (hSR : S ⊆ ridgeSet ℓ I J) :
    (∃ c, ∀ b ∈ S, curve ℓ J b = c) ∨
      ((∀ u v, u < v → Ioo u v ⊆ S → ¬∃ c, ∀ b ∈ Ioo u v, curve ℓ J b = c) ∧ ∀ b a, b ∈ S → IsTopOf (both ℓ) (I ×ˢ J) (b, a) → IsPeakOf (both ℓ) (I ×ˢ J) (b, a)) := by
  have an := (ridge_analytic hI hJ ha H hbend).2.mono hSR
  -- level near a point is level on the stretch
  have spread : ∀ b ∈ S, ∀ c, (∀ᶠ x in 𝓝 b, curve ℓ J x = c) → ∀ x ∈ S, curve ℓ J x = c := fun b hb c hc =>
    an.eqOn_of_preconnected_of_eventuallyEq (analyticOnNhd_const (v := c)) hS hb hc
  by_cases lev : ∃ c, ∀ b ∈ S, curve ℓ J b = c
  · exact Or.inl lev
  refine Or.inr ⟨fun u v huv hsub ⟨c, hc⟩ => ?_, fun b a hb ht => ?_⟩
  · have m : (u + v) / 2 ∈ Ioo u v := ⟨by linarith, by linarith⟩
    exact lev ⟨c, spread _ (hsub m) c (mem_of_superset (Ioo_mem_nhds m.1 m.2) hc)⟩
  · obtain ⟨h₁, h₂, h₃⟩ := (isTop_iff hI hJ ha.continuousOn H).mp ht
    refine (isPeak_iff hI hJ ha.continuousOn H).mpr ⟨h₁, h₂, h₁, ?_⟩
    rcases ((an b hb).sub (analyticAt_const (v := curve ℓ J b))).eventually_eq_zero_or_eventually_ne_zero with z | z
    · exact absurd ⟨curve ℓ J b, spread b hb _ (z.mono fun x hx => by simpa [sub_eq_zero] using hx)⟩ lev
    · rw [eventually_nhdsWithin_iff] at z
      filter_upwards [z, h₃.2] with x hx hle hR hne
      exact lt_of_le_of_ne (hle hR) fun e => hx hne (by simp [e])

end Surpyval.CountingPeaksSlopes

#print axioms Surpyval.CountingPeaksSlopes.ridge_slopes
#print axioms Surpyval.CountingPeaksSlopes.flat_points_bijOn
#print axioms Surpyval.CountingPeaksSlopes.ridge_analytic
#print axioms Surpyval.CountingPeaksSlopes.level_or_peaks
