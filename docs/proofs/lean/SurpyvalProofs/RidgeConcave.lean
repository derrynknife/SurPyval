import SurpyvalProofs.Ridge

/-!
# One curve, with several numbers free

Theorem 1 (a) and (b) of `docs/proofs/ph_one_curve.rst`, for any function `ℓ b k` that is strictly
concave in `k`.

`b` is in `I`, an open set of any space `B` (the shape; an interval with its ends in it is a space of
its own). `k` is in `J`, an open set of a space `E` with finitely many dimensions (the rate and the
coefficients). That `J` is convex is a part of "strictly concave on `J`".
-/

open Set Filter Topology

namespace Surpyval

/-- `k` is a point of `J`, and `f` is nowhere higher on `J`. -/
def Highest {E : Type*} (f : E → ℝ) (J : Set E) (k : E) : Prop := k ∈ J ∧ ∀ k' ∈ J, f k' ≤ f k

/-- `R`: the `b` in `I` at which `ℓ b` has a highest point. -/
def curveSet {B E : Type*} (ℓ : B → E → ℝ) (I : Set B) (J : Set E) : Set B :=
  {b | b ∈ I ∧ ∃ k, Highest (ℓ b) J k}

open Classical in
/-- `k(b)`: the highest point at `b` (and 0 where there is none). -/
noncomputable def highestAt {B E : Type*} [Zero E] (ℓ : B → E → ℝ) (J : Set E) (b : B) : E :=
  if h : ∃ k, Highest (ℓ b) J k then h.choose else 0

/-- `ℓ*(b)`: the highest value at `b`. -/
noncomputable def highCurve {B E : Type*} [Zero E] (ℓ : B → E → ℝ) (J : Set E) (b : B) : ℝ :=
  ℓ b (highestAt ℓ J b)

lemma highestAt_spec {B E : Type*} [Zero E] {ℓ : B → E → ℝ} {J : Set E} {b : B}
    (h : ∃ k, Highest (ℓ b) J k) : Highest (ℓ b) J (highestAt ℓ J b) := by
  unfold highestAt; rw [dite_eq_left h]; exact h.choose_spec

section

variable {B E : Type*} [TopologicalSpace B] [NormedAddCommGroup E] [NormedSpace ℝ E]
  {ℓ : B → E → ℝ} {I : Set B} {J : Set E}

lemma Highest.lt {f : E → ℝ} (hf : StrictConcaveOn ℝ J f) {k k' : E} (h : Highest f J k)
    (hk' : k' ∈ J) (hne : k' ≠ k) : f k' < f k := by
  refine lt_of_le_of_ne (h.2 k' hk') fun he => hne ?_
  exact hf.eq_of_isMaxOn (fun x hx => by rw [mem_ofPred_eq, he]; exact h.2 x hx)
    (fun x hx => h.2 x hx) hk' h.1

lemma Highest.unique {f : E → ℝ} (hf : StrictConcaveOn ℝ J f) {k k' : E} (h : Highest f J k)
    (h' : Highest f J k') : k' = k := by
  by_contra hne
  exact absurd (h'.2 k h.1) (not_le.mpr (h.lt hf h'.1 hne))

variable [FiniteDimensional ℝ E]

/-- Near a `b₀` with a highest point every `b` has one, and it is near that of `b₀`. -/
lemma highestAt_near (hI : IsOpen I) (hJ : IsOpen J)
    (hc : ContinuousOn (fun q : B × E => ℓ q.1 q.2) (I ×ˢ J))
    (H : ∀ b ∈ I, StrictConcaveOn ℝ J (ℓ b)) {b₀ : B} (hb₀ : b₀ ∈ curveSet ℓ I J) {ε : ℝ}
    (hε : 0 < ε) :
    ∀ᶠ b in 𝓝 b₀, b ∈ curveSet ℓ I J ∧ dist (highestAt ℓ J b) (highestAt ℓ J b₀) < ε := by
  have : ProperSpace E := FiniteDimensional.proper ℝ E
  obtain ⟨hbI, hex⟩ := hb₀
  have h₀ := highestAt_spec hex
  set k₀ := highestAt ℓ J b₀ with hk₀
  obtain ⟨r, hr, hball⟩ := Metric.isOpen_iff.mp hJ k₀ h₀.1
  obtain ⟨δ, hδ, hδ2⟩ := exists_between (lt_min hr hε)
  have hsub : Metric.closedBall k₀ δ ⊆ J :=
    (Metric.closedBall_subset_ball (lt_of_lt_of_le hδ2 (min_le_left _ _))).trans hball
  have hsph : Metric.sphere k₀ δ ⊆ J := Metric.sphere_subset_closedBall.trans hsub
  have cont : ∀ k ∈ J, ContinuousAt (fun q : B × E => ℓ q.1 q.2) (b₀, k) := fun k hk =>
    hc.continuousAt ((hI.prod hJ).mem_nhds ⟨hbI, hk⟩)
  have hev : ∀ᶠ b in 𝓝 b₀, ∀ k ∈ Metric.sphere k₀ δ, ℓ b k < ℓ b k₀ := by
    refine (isCompact_sphere k₀ δ).eventually_forall_of_forall_eventually
      (P := fun b k => ℓ b k < ℓ b k₀) fun k hk => ?_
    have h1 : ContinuousAt (fun q : B × E => ℓ q.1 k₀) (b₀, k) :=
      ContinuousAt.comp (g := fun q : B × E => ℓ q.1 q.2) (f := fun q : B × E => (q.1, k₀))
        (x := (b₀, k)) (cont k₀ h₀.1)
        (continuousAt_fst.prodMk continuousAt_const)
    refine (cont k (hsph hk)).eventually_lt h1 (h₀.lt (H b₀ hbI) (hsph hk) ?_)
    rintro rfl
    rw [Metric.mem_sphere, dist_self] at hk
    exact hδ.ne hk
  filter_upwards [hev, hI.mem_nhds hbI] with b hlow hb
  -- the highest point of the ball
  have hcb : ContinuousOn (ℓ b) (Metric.closedBall k₀ δ) := fun k hk =>
    (ContinuousAt.comp (f := fun k : E => (b, k)) (g := fun q : B × E => ℓ q.1 q.2)
      (hc.continuousAt ((hI.prod hJ).mem_nhds ⟨hb, hsub hk⟩))
      (continuousAt_const.prodMk continuousAt_id)).continuousWithinAt
  obtain ⟨m, hm, hmax⟩ := (isCompact_closedBall k₀ δ).exists_isMaxOn
    ⟨k₀, Metric.mem_closedBall_self hδ.le⟩ hcb
  have hk₀m : ℓ b k₀ ≤ ℓ b m := hmax (Metric.mem_closedBall_self hδ.le)
  have hmδ : dist m k₀ < δ := by
    refine lt_of_le_of_ne hm fun he => ?_
    exact absurd (hlow m he) (not_lt.mpr hk₀m)
  -- is the highest of all
  have hbest : Highest (ℓ b) J m := by
    refine ⟨hsub hm, fun k hk => ?_⟩
    by_cases hin : k ∈ Metric.closedBall k₀ δ
    · exact hmax hin
    · have hd : δ < ‖k - k₀‖ := by
        rw [Metric.mem_closedBall, dist_eq_norm] at hin; exact not_le.mp hin
      have hn : 0 < ‖k - k₀‖ := hδ.trans hd
      set y := k₀ + (δ / ‖k - k₀‖) • (k - k₀) with hy
      have hys : y ∈ Metric.sphere k₀ δ := by
        rw [Metric.mem_sphere, dist_eq_norm, hy, add_sub_cancel_left, norm_smul, Real.norm_eq_abs,
          abs_of_pos (div_pos hδ hn), div_mul_cancel₀ _ hn.ne']
      have hseg : y ∈ segment ℝ k₀ k := by
        rw [segment_eq_image']
        exact ⟨δ / ‖k - k₀‖, ⟨(div_pos hδ hn).le, (div_le_one hn).mpr hd.le⟩, rfl⟩
      have h1 := (H b hb).concaveOn.min_le_of_mem_segment h₀.1 hk hseg
      have h2 := hlow y hys
      rcases min_le_iff.mp h1 with h3 | h3
      · exact absurd h2 (not_lt.mpr h3)
      · exact h3.trans (h2.le.trans hk₀m)
  have he := Highest.unique (H b hb) hbest (highestAt_spec ⟨m, hbest⟩)
  refine ⟨⟨hb, m, hbest⟩, ?_⟩
  rw [he]
  exact hmδ.trans (lt_of_lt_of_le hδ2 (min_le_right _ _))

/-- **Theorem 1 (a).** `R` is open, and `k(b)` and `ℓ*` are continuous on it. -/
theorem highestAt_continuous (hI : IsOpen I) (hJ : IsOpen J)
    (hc : ContinuousOn (fun q : B × E => ℓ q.1 q.2) (I ×ˢ J))
    (H : ∀ b ∈ I, StrictConcaveOn ℝ J (ℓ b)) :
    IsOpen (curveSet ℓ I J) ∧ ContinuousOn (highestAt ℓ J) (curveSet ℓ I J) ∧
      ContinuousOn (highCurve ℓ J) (curveSet ℓ I J) := by
  have cr : ∀ b ∈ curveSet ℓ I J, ContinuousAt (highestAt ℓ J) b := by
    intro b hb
    rw [Metric.continuousAt_iff']
    intro ε hε
    filter_upwards [highestAt_near hI hJ hc H hb hε] with b' h using h.2
  refine ⟨isOpen_iff_mem_nhds.mpr fun b hb => ?_,
    fun b hb => (cr b hb).continuousWithinAt, fun b hb => ContinuousAt.continuousWithinAt ?_⟩
  · filter_upwards [highestAt_near hI hJ hc H hb one_pos] with b' h using h.1
  · have h1 : ContinuousAt (fun q : B × E => ℓ q.1 q.2) (b, highestAt ℓ J b) :=
      hc.continuousAt ((hI.prod hJ).mem_nhds ⟨hb.1, (highestAt_spec hb.2).1⟩)
    exact ContinuousAt.comp (f := fun b : B => (b, highestAt ℓ J b)) h1
      (continuousAt_id.prodMk (cr b hb))

lemma tendsto_highestAt (hI : IsOpen I) (hJ : IsOpen J)
    (hc : ContinuousOn (fun q : B × E => ℓ q.1 q.2) (I ×ˢ J))
    (H : ∀ b ∈ I, StrictConcaveOn ℝ J (ℓ b)) {b : B} (hb : b ∈ curveSet ℓ I J) :
    Tendsto (fun b' => (b', highestAt ℓ J b')) (𝓝 b) (𝓝 (b, highestAt ℓ J b)) := by
  obtain ⟨ho, hr, -⟩ := highestAt_continuous hI hJ hc H
  exact continuousAt_id.prodMk (hr.continuousAt (ho.mem_nhds hb))

omit [FiniteDimensional ℝ E] in
/-- A top is on the curve. -/
lemma IsTopOf.on_curve (hJ : IsOpen J) (H : ∀ b ∈ I, StrictConcaveOn ℝ J (ℓ b)) {b : B} {k : E}
    (h : IsTopOf (fun q : B × E => ℓ q.1 q.2) (I ×ˢ J) (b, k)) :
    b ∈ curveSet ℓ I J ∧ k = highestAt ℓ J b := by
  obtain ⟨⟨hb, hk⟩, hev⟩ := h
  simp only at hb hk
  have h1 : Tendsto (fun k' : E => (b, k')) (𝓝 k) (𝓝 (b, k)) :=
    continuousAt_const.prodMk continuousAt_id
  have hloc : IsLocalMaxOn (ℓ b) J k := by
    refine Filter.Eventually.filter_mono nhdsWithin_le_nhds ?_
    filter_upwards [h1.eventually hev, hJ.mem_nhds hk] with k' h2 h3 using h2 ⟨hb, h3⟩
  have hbest : Highest (ℓ b) J k :=
    ⟨hk, fun k' hk' => IsMaxOn.of_isLocalMaxOn_of_concaveOn hk hloc (H b hb).concaveOn hk'⟩
  exact ⟨⟨hb, k, hbest⟩, (Highest.unique (H b hb) hbest (highestAt_spec ⟨k, hbest⟩)).symm⟩

/-- **Theorem 1 (b), for tops.** -/
theorem isTop_iff_highCurve (hI : IsOpen I) (hJ : IsOpen J)
    (hc : ContinuousOn (fun q : B × E => ℓ q.1 q.2) (I ×ˢ J))
    (H : ∀ b ∈ I, StrictConcaveOn ℝ J (ℓ b)) {b : B} {k : E} :
    IsTopOf (fun q : B × E => ℓ q.1 q.2) (I ×ˢ J) (b, k) ↔
      b ∈ curveSet ℓ I J ∧ k = highestAt ℓ J b ∧ IsTopOf (highCurve ℓ J) (curveSet ℓ I J) b := by
  constructor
  · intro h
    obtain ⟨hb, rfl⟩ := h.on_curve hJ H
    refine ⟨hb, rfl, hb, ?_⟩
    filter_upwards [(tendsto_highestAt hI hJ hc H hb).eventually h.2] with b' h' hb'
    exact h' ⟨hb'.1, (highestAt_spec hb'.2).1⟩
  · rintro ⟨hb, rfl, -, hev⟩
    refine ⟨⟨hb.1, (highestAt_spec hb.2).1⟩, ?_⟩
    have ho := (highestAt_continuous hI hJ hc H).1
    have h1 : Tendsto (Prod.fst : B × E → B) (𝓝 (b, highestAt ℓ J b)) (𝓝 b) :=
      continuous_fst.tendsto _
    filter_upwards [h1.eventually hev, h1.eventually (ho.mem_nhds hb)] with q hq hqR hqS
    exact ((highestAt_spec hqR.2).2 _ hqS.2).trans (hq hqR)

/-- **Theorem 1 (b).** `(b, k)` is a peak of `ℓ` if and only if `b ∈ R`, `k = k(b)`, and `b` is a peak
of `ℓ*`. -/
theorem isPeak_iff_highCurve (hI : IsOpen I) (hJ : IsOpen J)
    (hc : ContinuousOn (fun q : B × E => ℓ q.1 q.2) (I ×ˢ J))
    (H : ∀ b ∈ I, StrictConcaveOn ℝ J (ℓ b)) {b : B} {k : E} :
    IsPeakOf (fun q : B × E => ℓ q.1 q.2) (I ×ˢ J) (b, k) ↔
      b ∈ curveSet ℓ I J ∧ k = highestAt ℓ J b ∧ IsPeakOf (highCurve ℓ J) (curveSet ℓ I J) b := by
  constructor
  · intro h
    obtain ⟨hb, rfl⟩ := h.isTop.on_curve hJ H
    refine ⟨hb, rfl, hb, ?_⟩
    filter_upwards [(tendsto_highestAt hI hJ hc H hb).eventually h.2] with b' h' hb' hne
    exact h' ⟨hb'.1, (highestAt_spec hb'.2).1⟩ (fun he => hne (congrArg Prod.fst he))
  · rintro ⟨hb, rfl, -, hev⟩
    refine ⟨⟨hb.1, (highestAt_spec hb.2).1⟩, ?_⟩
    have ho := (highestAt_continuous hI hJ hc H).1
    have h1 : Tendsto (Prod.fst : B × E → B) (𝓝 (b, highestAt ℓ J b)) (𝓝 b) :=
      continuous_fst.tendsto _
    filter_upwards [h1.eventually hev, h1.eventually (ho.mem_nhds hb)] with q hq hqR hqS hne
    obtain ⟨b', k'⟩ := q
    rcases eq_or_ne b' b with rfl | hb'
    · exact (highestAt_spec hqR.2).lt (H _ hqS.1) hqS.2 (fun he => hne (congrArg (Prod.mk b') he))
    · exact lt_of_le_of_lt ((highestAt_spec hqR.2).2 _ hqS.2) (hq hqR hb')

/-- The peaks of `ℓ` are one to one with those of the curve. -/
theorem peaks_bijOn_highCurve (hI : IsOpen I) (hJ : IsOpen J)
    (hc : ContinuousOn (fun q : B × E => ℓ q.1 q.2) (I ×ˢ J))
    (H : ∀ b ∈ I, StrictConcaveOn ℝ J (ℓ b)) :
    BijOn Prod.fst {q | IsPeakOf (fun q : B × E => ℓ q.1 q.2) (I ×ˢ J) q}
      {b | IsPeakOf (highCurve ℓ J) (curveSet ℓ I J) b} := by
  refine ⟨?_, ?_, ?_⟩
  · rintro ⟨b, k⟩ h
    exact ((isPeak_iff_highCurve hI hJ hc H).mp h).2.2
  · rintro ⟨b, k⟩ h ⟨b', k'⟩ h' (rfl : b = b')
    rw [((isPeak_iff_highCurve hI hJ hc H).mp h).2.1, ((isPeak_iff_highCurve hI hJ hc H).mp h').2.1]
  · intro b h
    exact ⟨(b, highestAt ℓ J b), (isPeak_iff_highCurve hI hJ hc H).mpr ⟨h.1, rfl, h⟩, rfl⟩

end

end Surpyval

#print axioms Surpyval.highestAt_continuous
#print axioms Surpyval.isTop_iff_highCurve
#print axioms Surpyval.isPeak_iff_highCurve
#print axioms Surpyval.peaks_bijOn_highCurve
