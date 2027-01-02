import SurpyvalProofs.OneNumber

/-!
# When any data have more than one peak

Theorem 4 of `docs/proofs/equal_peaks.rst`. The curve is `bestLik`, the highest log-likelihood that each
shape can have. For any legal data, in any mix of failures, censoring and windows, there is more than one
peak if and only if the curve has two humps (`more_than_one_peak_iff`). Where every shape has a best scale
that is five shapes at which it is low, high, low, high and low (`five_shapes_iff`).
-/

open Real Set Filter Topology ContDiff

namespace Surpyval

/-! ## The curve is analytic wherever there is a best scale

`Strip.lean` has it where every shape has a best scale. Here the shapes with one are enough. -/

section Local

variable {ℓ : ℝ → ℝ → ℝ}

/-- Analytic in both numbers, and bent down in the second. -/
structure Bent (ℓ : ℝ → ℝ → ℝ) : Prop where
  analytic : ∀ b a : ℝ, 0 < b → 0 < a → AnalyticAt ℝ (fun q : ℝ × ℝ => ℓ q.1 q.2) (b, a)
  bends : ∀ b a : ℝ, 0 < b → 0 < a → deriv (deriv (ℓ b)) a < 0
  ridge : HasRidge ℓ (Ioi 0) (Ioi 0)

namespace Bent

lemma continuousOn (h : Bent ℓ) :
    ContinuousOn (fun q : ℝ × ℝ => ℓ q.1 q.2) (Ioi (0 : ℝ) ×ˢ Ioi (0 : ℝ)) :=
  fun q hq => (h.analytic q.1 q.2 hq.1 hq.2).continuousAt.continuousWithinAt

lemma open_ridge (h : Bent ℓ) : IsOpen (ridgeSet ℓ (Ioi 0) (Ioi 0)) :=
  (ridge_continuous isOpen_Ioi isOpen_Ioi h.continuousOn h.ridge).1

lemma slope_eq (h : Bent ℓ) {b a : ℝ} (hb : 0 < b) (ha : 0 < a) :
    Concave2.slope ℓ (b, a) = deriv (ℓ b) a := by
  have h1 := (h.analytic b a hb ha).differentiableAt.hasFDerivAt
  have h2 : HasDerivAt (fun a : ℝ => (b, a)) (0, 1) a :=
    (hasDerivAt_const a b).prodMk (hasDerivAt_id a)
  exact (HasFDerivAt.comp_hasDerivAt (l := fun q : ℝ × ℝ => ℓ q.1 q.2) a h1 h2).deriv.symm

lemma analyticAt_slope (h : Bent ℓ) {b a : ℝ} (hb : 0 < b) (ha : 0 < a) :
    AnalyticAt ℝ (Concave2.slope ℓ) (b, a) :=
  AnalyticAt.comp (g := ContinuousLinearMap.apply ℝ ℝ ((0, 1) : ℝ × ℝ))
    (ContinuousLinearMap.analyticAt _ _) (h.analytic b a hb ha).fderiv

/-- The best second number is analytic in the first. -/
lemma analyticAt_ridge (h : Bent ℓ) {b : ℝ} (hb : b ∈ ridgeSet ℓ (Ioi 0) (Ioi 0)) :
    AnalyticAt ℝ (bestAt ℓ (Ioi 0)) b := by
  have hb0 : 0 < b := hb.1
  have ha : 0 < bestAt ℓ (Ioi 0) b := (ridge_spec hb.2).1
  set u : ℝ × ℝ := (b, bestAt ℓ (Ioi 0) b) with hu
  have hs := h.analyticAt_slope hb0 ha
  have zero : ∀ b' ∈ ridgeSet ℓ (Ioi 0) (Ioi 0), Concave2.slope ℓ (b', bestAt ℓ (Ioi 0) b') = 0 := by
    intro b' hb'
    have hr := ridge_spec hb'.2
    have hr0 : 0 < bestAt ℓ (Ioi 0) b' := hr.1
    rw [h.slope_eq hb'.1 hr0]
    refine IsLocalMax.deriv_eq_zero ?_
    filter_upwards [Ioi_mem_nhds hr0] with a' ha'
    exact hr.le ha'
  have hc : ContDiffAt ℝ ω (Concave2.slope ℓ) u := hs.contDiffAt
  have hval : (fderiv ℝ (Concave2.slope ℓ) u ∘L .inr ℝ ℝ ℝ) 1 < 0 := by
    have h1 := hs.differentiableAt.hasFDerivAt
    have h2 : HasDerivAt (fun a : ℝ => (b, a)) (0, 1) (bestAt ℓ (Ioi 0) b) :=
      (hasDerivAt_const _ b).prodMk (hasDerivAt_id _)
    have h3 := HasFDerivAt.comp_hasDerivAt (l := Concave2.slope ℓ) _ h1 h2
    have h4 : (Concave2.slope ℓ ∘ fun a : ℝ => (b, a)) =ᶠ[𝓝 (bestAt ℓ (Ioi 0) b)] deriv (ℓ b) := by
      filter_upwards [Ioi_mem_nhds ha] with a' ha'
      exact h.slope_eq hb0 ha'
    have h5 := h4.deriv_eq
    rw [h3.deriv] at h5
    have h6 := h.bends b _ hb0 ha
    rw [← h5] at h6
    simpa using h6
  have hinv : (fderiv ℝ (Concave2.slope ℓ) u ∘L .inr ℝ ℝ ℝ).IsInvertible := by
    set L := fderiv ℝ (Concave2.slope ℓ) u ∘L .inr ℝ ℝ ℝ with hL
    refine ⟨ContinuousLinearEquiv.unitsEquivAut ℝ (Units.mk0 (L 1) hval.ne), ?_⟩
    ext; simp
  have hψ := hc.contDiffAt_implicitFunction (by simp) hinv
  have hev := hc.eventually_apply_eq_iff_implicitFunction (by simp) hinv
  have ht := tendsto_ridge isOpen_Ioi isOpen_Ioi h.continuousOn h.ridge hb
  refine hψ.analyticAt.congr ?_
  filter_upwards [ht.eventually hev, h.open_ridge.mem_nhds hb] with b' h1 hb'
  exact h1.mp (by rw [zero b' hb', hu, zero b hb])

lemma analyticAt_curve (h : Bent ℓ) {b : ℝ} (hb : b ∈ ridgeSet ℓ (Ioi 0) (Ioi 0)) :
    AnalyticAt ℝ (curve ℓ (Ioi 0)) b := by
  have h1 : AnalyticAt ℝ (fun b' : ℝ => (b', bestAt ℓ (Ioi 0) b')) b :=
    analyticAt_id.prod (h.analyticAt_ridge hb)
  exact AnalyticAt.comp (g := fun q : ℝ × ℝ => ℓ q.1 q.2)
    (f := fun b' : ℝ => (b', bestAt ℓ (Ioi 0) b')) (x := b)
    (h.analytic b _ hb.1 (ridge_spec hb.2).1) h1

/-- **A hump has a peak.** The curve is lower at `e₀` and at `e₁` than at some place between them, and
there is a best second number all the way. Then it has a peak between them. -/
lemma peak_in_hump (h : Bent ℓ) {e₀ m₀ e₁ : ℝ} (h0 : e₀ < m₀) (h1 : m₀ < e₁)
    (hI : Icc e₀ e₁ ⊆ ridgeSet ℓ (Ioi 0) (Ioi 0))
    (l₀ : curve ℓ (Ioi 0) e₀ < curve ℓ (Ioi 0) m₀) (l₁ : curve ℓ (Ioi 0) e₁ < curve ℓ (Ioi 0) m₀) :
    ∃ m ∈ Ioo e₀ e₁, IsPeakOf (curve ℓ (Ioi 0)) (ridgeSet ℓ (Ioi 0) (Ioi 0)) m := by
  have hcont : ContinuousOn (curve ℓ (Ioi 0)) (Icc e₀ e₁) := fun x hx =>
    (h.analyticAt_curve (hI hx)).continuousAt.continuousWithinAt
  have hm₀ : m₀ ∈ Icc e₀ e₁ := ⟨h0.le, h1.le⟩
  obtain ⟨m, hm, hmax⟩ := isCompact_Icc.exists_isMaxOn ⟨m₀, hm₀⟩ hcont
  have low₀ : curve ℓ (Ioi 0) e₀ < curve ℓ (Ioi 0) m := lt_of_lt_of_le l₀ (hmax hm₀)
  have low₁ : curve ℓ (Ioi 0) e₁ < curve ℓ (Ioi 0) m := lt_of_lt_of_le l₁ (hmax hm₀)
  have hm' : m ∈ Ioo e₀ e₁ := by
    refine ⟨lt_of_le_of_ne hm.1 ?_, lt_of_le_of_ne hm.2 ?_⟩
    · rintro rfl; exact lt_irrefl _ low₀
    · rintro rfl; exact lt_irrefl _ low₁
  refine ⟨m, hm', hI hm, ?_⟩
  rcases (h.analyticAt_curve (hI hm)).eventually_eq_or_eventually_ne
      (analyticAt_const (v := curve ℓ (Ioi 0) m)) with hlevel | hne
  · exfalso
    have hall : EqOn (curve ℓ (Ioi 0)) (fun _ => curve ℓ (Ioi 0) m) (Icc e₀ e₁) :=
      AnalyticOnNhd.eqOn_of_preconnected_of_eventuallyEq (fun x hx => h.analyticAt_curve (hI hx))
        (fun x _ => analyticAt_const) isPreconnected_Icc hm hlevel
    exact absurd (hall ⟨le_rfl, (h0.trans h1).le⟩) low₀.ne
  · filter_upwards [eventually_nhdsWithin_iff.mp hne, Icc_mem_nhds hm'.1 hm'.2] with x hx hxI _ hxm
    exact lt_of_le_of_ne (hmax hxI) (hx hxm)

end Bent

end Local

/-! ## For the rows of data -/

variable {rows : List Row}

/-- If some shape has a best scale, some row says more than that a unit was still running, in a window without an end. -/
lemma curved_of_best (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) {b : ℝ}
    (hb : b ∈ bestShapes rows) : ∃ row ∈ rows, row.Curved := by
  by_contra hcon
  push Not at hcon
  obtain ⟨k, -, hk, e⟩ := sample_line h hcon hb.1
  obtain ⟨hb0, alpha, ha, hmax⟩ := hb
  have hr : 0 < alpha ^ (-b) := rpow_pos_of_pos ha _
  have h1 := hmax _ (scaleAt_pos (beta := b) (half_pos hr))
  rw [e _ (half_pos hr)] at h1
  have h2 := e _ hr
  rw [scaleAt_rate ha hb0] at h2
  rw [h2] at h1
  nlinarith [mul_pos (hk hs) hr]

lemma bent_rateLik (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) {b₀ : ℝ}
    (hb₀ : b₀ ∈ bestShapes rows) : Bent (rateLik rows) where
  analytic := fun b lam hb hl => analyticAt_rateLik (q := (b, lam)) h hb hl
  bends := by
    intro b lam hb hl
    obtain ⟨f', f'', hf⟩ := falls_sample h hb
    have e : deriv (rateLik rows b) =ᶠ[𝓝 lam] f' := by
      filter_upwards [Ioi_mem_nhds hl] with r hr
      exact (hf r hr).1.deriv
    rw [e.deriv_eq, (hf lam hl).2.1.deriv]
    exact (hf lam hl).2.2.2 (curved_of_best h hs hb₀)
  ridge := hasRidge_rateLik h hs

/-- The shapes with a best scale are an open set. -/
lemma isOpen_bestShapes (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) :
    IsOpen (bestShapes rows) := by
  rw [← ridgeSet_rateLik h hs]
  exact (ridge_continuous isOpen_Ioi isOpen_Ioi (continuousOn_rateLik h) (hasRidge_rateLik h hs)).1

/-- **A hump**: the curve is lower at `b₁` and at `b₃` than at `b₂` between them, and every shape from `b₁`
to `b₃` has a best scale. -/
def Hump (rows : List Row) (b₁ b₂ b₃ : ℝ) : Prop :=
  b₁ < b₂ ∧ b₂ < b₃ ∧ Icc b₁ b₃ ⊆ bestShapes rows ∧
    bestLik rows b₁ < bestLik rows b₂ ∧ bestLik rows b₃ < bestLik rows b₂

/-- **Three shapes prove a peak**: a hump has one in it. -/
theorem Hump.peak (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) {b₁ b₂ b₃ : ℝ}
    (hH : Hump rows b₁ b₂ b₃) : ∃ a b, IsPeak rows a b ∧ b₁ < b ∧ b < b₃ := by
  obtain ⟨h1, h2, hI, l1, l3⟩ := hH
  have m1 : b₁ ∈ Icc b₁ b₃ := ⟨le_rfl, (h1.trans h2).le⟩
  have m2 : b₂ ∈ Icc b₁ b₃ := ⟨h1.le, h2.le⟩
  have m3 : b₃ ∈ Icc b₁ b₃ := ⟨(h1.trans h2).le, le_rfl⟩
  have hc := curve_rateLik h hs
  rw [← hc (hI m1), ← hc (hI m2)] at l1
  rw [← hc (hI m3), ← hc (hI m2)] at l3
  obtain ⟨m, hm, hp⟩ := (bent_rateLik h hs (hI m2)).peak_in_hump h1 h2
    (by rw [ridgeSet_rateLik h hs]; exact hI) l1 l3
  rw [ridgeSet_rateLik h hs] at hp
  obtain ⟨⟨a, b⟩, hab, e⟩ := (peaks_of_curve h hs).surjOn (show m ∈ _ from hp.congr hc)
  exact ⟨a, b, hab, by rw [show b = m from e]; exact hm.1, by rw [show b = m from e]; exact hm.2⟩

/-- Around the shape of a peak there is a hump, as narrow as one likes. -/
lemma hump_at_peak (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) {b e : ℝ}
    (hp : IsPeakOf (bestLik rows) (bestShapes rows) b) (he : 0 < e) :
    ∃ b₁ b₃, b - e < b₁ ∧ b₃ < b + e ∧ Hump rows b₁ b b₃ := by
  obtain ⟨d, hd, hball⟩ := Metric.eventually_nhds_iff.mp
    (hp.2.and ((isOpen_bestShapes h hs).mem_nhds hp.1))
  set t := min d e / 2 with ht
  have t0 : 0 < t := half_pos (lt_min hd he)
  have td : t < d := by linarith [min_le_left d e]
  have te : t < e := by linarith [min_le_right d e]
  have near : ∀ c ∈ Icc (b - t) (b + t), dist c b < d := fun c hc => by
    rw [Real.dist_eq, abs_lt]; constructor <;> linarith [hc.1, hc.2]
  have hI : Icc (b - t) (b + t) ⊆ bestShapes rows := fun c hc => (hball (near c hc)).2
  have n1 : b - t ∈ Icc (b - t) (b + t) := ⟨le_rfl, by linarith⟩
  have n3 : b + t ∈ Icc (b - t) (b + t) := ⟨by linarith, le_rfl⟩
  exact ⟨b - t, b + t, by linarith, by linarith, by linarith, by linarith, hI,
    (hball (near _ n1)).1 (hI n1) (by linarith), (hball (near _ n3)).1 (hI n3) (by linarith)⟩

/-- There is more than one peak. -/
def ManyPeaks (rows : List Row) : Prop :=
  ∃ a b a' b', IsPeak rows a b ∧ IsPeak rows a' b' ∧ (a, b) ≠ (a', b')

/-- Two peaks have two shapes. -/
lemma ManyPeaks.shapes (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says)
    (hm : ManyPeaks rows) : ∃ b b', b < b' ∧ IsPeakOf (bestLik rows) (bestShapes rows) b ∧
      IsPeakOf (bestLik rows) (bestShapes rows) b' := by
  obtain ⟨a, b, a', b', hp, hp', hne⟩ := hm
  have hB := peaks_of_curve h hs
  have q : IsPeakOf (bestLik rows) (bestShapes rows) b :=
    hB.mapsTo (show (a, b) ∈ {p : ℝ × ℝ | IsPeak rows p.1 p.2} from hp)
  have q' : IsPeakOf (bestLik rows) (bestShapes rows) b' :=
    hB.mapsTo (show (a', b') ∈ {p : ℝ × ℝ | IsPeak rows p.1 p.2} from hp')
  have hbb : b ≠ b' := fun e => hne (hB.injOn hp hp' e)
  rcases lt_or_gt_of_ne hbb with h1 | h1
  · exact ⟨b, b', h1, q, q'⟩
  · exact ⟨b', b, h1, q', q⟩

/-- **Theorem 4, for any data.** Let the rows be legal, in any mix of exact failures, units still running,
units found failed, failures in a range, and windows of any kind, and let some row say something. There is
more than one peak if and only if the curve has two humps, one after the other. -/
theorem more_than_one_peak_iff (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) :
    ManyPeaks rows ↔ ∃ b₁ b₂ b₃ b₄ b₅ b₆, b₃ ≤ b₄ ∧ Hump rows b₁ b₂ b₃ ∧ Hump rows b₄ b₅ b₆ := by
  constructor
  · intro hm
    obtain ⟨b, b', hbb, hp, hp'⟩ := hm.shapes h hs
    obtain ⟨b₁, b₃, -, h3, H⟩ := hump_at_peak h hs hp (half_pos (sub_pos.mpr hbb))
    obtain ⟨b₄, b₆, h4, -, H'⟩ := hump_at_peak h hs hp' (half_pos (sub_pos.mpr hbb))
    exact ⟨b₁, b, b₃, b₄, b', b₆, by linarith, H, H'⟩
  · rintro ⟨b₁, b₂, b₃, b₄, b₅, b₆, h34, H, H'⟩
    obtain ⟨a, b, hp, -, h1⟩ := H.peak h hs
    obtain ⟨a', b', hp', h2, -⟩ := H'.peak h hs
    refine ⟨a, b, a', b', hp, hp', fun e => ?_⟩
    rw [Prod.mk.injEq] at e
    linarith [e.2]

/-- **When every shape has a best scale**: some unit is known to have lived past the start of its window,
and some unit is known to have failed, in a window without an end. (In words: not all of the failures are of
units known only because they had failed by some age.) -/
theorem every_shape_has_best (h : ∀ row ∈ rows, row.Legal) (ha : ∃ row ∈ rows, row.l < row.aliveAt)
    (hf : ∃ row ∈ rows, row.FailedOpen) : bestShapes rows = Ioi 0 := by
  have hs : ∃ row ∈ rows, row.Says := by
    obtain ⟨⟨seen, l, r, n⟩, hrow, hl⟩ := ha
    refine ⟨_, hrow, ?_⟩
    cases seen with
    | failedAt x => trivial
    | running x => exact hl
    | failedBy x => exact absurd hl (lt_irrefl _)
    | failedBetween a b => exact Or.inl hl
  ext b
  exact ⟨fun hb => hb.1, fun hb => ⟨hb, (one_scale_iff h hb hs).mpr ⟨ha, Or.inl hf⟩⟩⟩

/-- **Theorem 4, five shapes.** If every shape has a best scale, there is more than one peak if and only if
there are five shapes, from small to large, at which the curve is low, high, low, high and low. -/
theorem five_shapes_iff (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says)
    (hbest : bestShapes rows = Ioi 0) :
    ManyPeaks rows ↔ ∃ b₁ b₂ b₃ b₄ b₅, 0 < b₁ ∧ b₁ < b₂ ∧ b₂ < b₃ ∧ b₃ < b₄ ∧ b₄ < b₅ ∧
      bestLik rows b₁ < bestLik rows b₂ ∧ bestLik rows b₃ < bestLik rows b₂ ∧
      bestLik rows b₃ < bestLik rows b₄ ∧ bestLik rows b₅ < bestLik rows b₄ := by
  rw [more_than_one_peak_iff h hs]
  constructor
  · rintro ⟨b₁, b₂, b₃, b₄, b₅, b₆, h34, ⟨h12, h23, hI, l1, l3⟩, ⟨h45, h56, -, l4, l6⟩⟩
    have h0 : 0 < b₁ := (hI ⟨le_rfl, (h12.trans h23).le⟩).1
    rcases le_total (bestLik rows b₃) (bestLik rows b₄) with hle | hle
    · exact ⟨b₁, b₂, b₃, b₅, b₆, h0, h12, h23, h34.trans_lt h45, h56, l1, l3, hle.trans_lt l4, l6⟩
    · exact ⟨b₁, b₂, b₄, b₅, b₆, h0, h12, h23.trans_le h34, h45, h56, l1, hle.trans_lt l3, l4, l6⟩
  · rintro ⟨b₁, b₂, b₃, b₄, b₅, h0, h12, h23, h34, h45, l1, l3, l3', l5⟩
    refine ⟨b₁, b₂, b₃, b₃, b₄, b₅, le_rfl, ⟨h12, h23, ?_, l1, l3⟩, ⟨h34, h45, ?_, l3', l5⟩⟩
    · rw [hbest]; exact fun c hc => lt_of_lt_of_le h0 hc.1
    · rw [hbest]; exact fun c hc => lt_of_lt_of_le (h0.trans (h12.trans h23)) hc.1

end Surpyval

#print axioms Surpyval.Hump.peak
#print axioms Surpyval.more_than_one_peak_iff
#print axioms Surpyval.every_shape_has_best
#print axioms Surpyval.five_shapes_iff
