import SurpyvalProofs.Between

/-!
# The peaks of a Weibull are those of one curve

`peaks_of_curve`: for legal data in which some row says something, the peaks of the log-likelihood in
the scale and the shape are one to one with those of a curve in the shape alone, the highest
log-likelihood that each shape can have. It is Theorem 1 of `docs/proofs/counting_peaks.rst` with
Theorem 2 for its hypothesis, for the Weibull. A search along the shape alone misses no peak and
finds none that is not there.

The curve is looked at where there is a best scale (`bestShapes`). At other shapes the highest value
is only come near to, as the scale goes to 0 or grows without end, and there is no peak.
-/

open Real Set Filter Topology

namespace Surpyval

/-- The shapes at which some scale is the best. -/
def bestShapes (rows : List Row) : Set ℝ :=
  {beta | 0 < beta ∧ ∃ alpha, 0 < alpha ∧ ∀ a, 0 < a → logLik rows a beta ≤ logLik rows alpha beta}

/-- The curve: the highest log-likelihood (the least upper bound) of the Weibulls with the shape
`beta`. -/
noncomputable def bestLik (rows : List Row) (beta : ℝ) : ℝ :=
  sSup ((fun a => logLik rows a beta) '' Ioi 0)

/-- At a shape with a best scale the curve is the log-likelihood there. -/
lemma bestLik_eq {rows : List Row} {alpha beta : ℝ} (ha : 0 < alpha)
    (h : ∀ a, 0 < a → logLik rows a beta ≤ logLik rows alpha beta) :
    bestLik rows beta = logLik rows alpha beta := by
  refine IsGreatest.csSup_eq ⟨⟨alpha, ha, rfl⟩, ?_⟩
  rintro _ ⟨a, ha', rfl⟩
  exact h a ha'

/-- **From the scale to the rate and back.** `(alpha, beta)` is a peak if and only if
`(beta, alpha ^ (-beta))`, the shape first and then the rate, is a peak of the log-likelihood in
those two numbers. -/
theorem isPeak_iff_rate {rows : List Row} {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) :
    IsPeak rows alpha beta ↔
      IsPeakOf (fun q : ℝ × ℝ => logLik rows (scaleAt q.1 q.2) q.1) (Ioi 0 ×ˢ Ioi 0)
        (beta, alpha ^ (-beta)) := by
  have hl : 0 < alpha ^ (-beta) := rpow_pos_of_pos ha _
  constructor
  · rintro ⟨-, -, hev⟩
    refine ⟨⟨hb, hl⟩, ?_⟩
    have ht : Tendsto (fun q : ℝ × ℝ => (scaleAt q.1 q.2, q.1)) (𝓝 (beta, alpha ^ (-beta)))
        (𝓝 (alpha, beta)) := by
      have h1 : ContinuousAt (fun q : ℝ × ℝ => (scaleAt q.1 q.2, q.1)) (beta, alpha ^ (-beta)) :=
        (continuousAt_snd.rpow (continuousAt_const.div continuousAt_fst hb.ne')
          (Or.inl hl.ne')).prodMk continuousAt_fst
      have h2 := h1.tendsto
      simp only [scaleAt_rate ha hb] at h2
      exact h2
    filter_upwards [ht.eventually hev] with q hq hqS hne
    have h1 := hq fun he => hne ?_
    · simpa only [scaleAt_rate ha hb] using h1
    · have e1 : q.1 = beta := congrArg Prod.snd he
      have e2 : scaleAt q.1 q.2 = alpha := congrArg Prod.fst he
      refine Prod.ext e1 ?_
      rw [← e2, ← e1, rate_scaleAt hqS.1 hqS.2]
  · intro h
    have h1 := isPeak_of_rate h
    rwa [scaleAt_rate ha hb] at h1

/-- The log-likelihood is continuous in the shape and the rate at once. -/
lemma continuousOn_rateLik {rows : List Row} (h : ∀ row ∈ rows, row.Legal) :
    ContinuousOn (fun q : ℝ × ℝ => rateLik rows q.1 q.2) (Ioi 0 ×ˢ Ioi 0) :=
  fun _ hq => (analyticAt_rateLik h hq.1 hq.2).continuousAt.continuousWithinAt

/-- Hypothesis (H) of Theorem 1, for the Weibull: at every shape one best rate at most. -/
lemma hasRidge_rateLik {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hs : ∃ row ∈ rows, row.Says) : HasRidge (rateLik rows) (Ioi 0) (Ioi 0) := by
  intro beta hb
  rcases rate_shape h hs hb with ⟨m, hm, h1, h2⟩ | h1
  · refine Or.inl ⟨m, hm, ?_, ?_⟩
    · rw [Ioi_inter_Iic]; exact h1
    · rw [inter_eq_right.mpr (fun x hx => lt_of_lt_of_le hm hx)]; exact h2
  · exact Or.inr h1

/-- The shapes of the ridge are those with a best scale. -/
lemma ridgeSet_rateLik {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hs : ∃ row ∈ rows, row.Says) :
    ridgeSet (rateLik rows) (Ioi 0) (Ioi 0) = bestShapes rows := by
  ext beta
  constructor
  · rintro ⟨hb, m, hm⟩
    refine ⟨hb, scaleAt beta m, scaleAt_pos hm.1, fun a ha => ?_⟩
    have h1 := hm.le (a' := a ^ (-beta)) (rpow_pos_of_pos ha _)
    simpa only [rateLik, scaleAt_rate ha hb] using h1
  · rintro ⟨hb, alpha, ha, hmax⟩
    refine ⟨hb, ?_⟩
    have hl : 0 < alpha ^ (-beta) := rpow_pos_of_pos ha _
    have hm : ∀ x, 0 < x → rateLik rows beta x ≤ rateLik rows beta (alpha ^ (-beta)) := by
      intro x hx
      unfold rateLik
      rw [scaleAt_rate ha hb]; exact hmax _ (scaleAt_pos hx)
    rcases hasRidge_rateLik h hs beta hb with h1 | h1 | h1
    · exact h1
    · have h2 := h1 (show alpha ^ (-beta) ∈ Ioi 0 from hl)
        (show alpha ^ (-beta) + 1 ∈ Ioi 0 from add_pos hl one_pos) (by linarith)
      exact absurd (hm _ (add_pos hl one_pos)) (not_le.mpr h2)
    · have h2 := h1 (show alpha ^ (-beta) / 2 ∈ Ioi 0 from half_pos hl)
        (show alpha ^ (-beta) ∈ Ioi 0 from hl) (by linarith)
      exact absurd (hm _ (half_pos hl)) (not_le.mpr h2)

/-- On them the two ways to write the curve agree. -/
lemma curve_rateLik {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hs : ∃ row ∈ rows, row.Says) :
    EqOn (curve (rateLik rows) (Ioi 0)) (bestLik rows) (bestShapes rows) := by
  intro beta hbeta
  rw [← ridgeSet_rateLik h hs] at hbeta
  have hr := ridge_spec hbeta.2
  have h2 : bestLik rows beta =
      logLik rows (scaleAt beta (bestAt (rateLik rows) (Ioi 0) beta)) beta := by
    refine bestLik_eq (scaleAt_pos hr.1) fun a ha => ?_
    have h1 := hr.le (a' := a ^ (-beta)) (rpow_pos_of_pos ha _)
    unfold rateLik at h1 ⊢
    rwa [scaleAt_rate ha hbeta.1] at h1
  exact h2.symm

lemma IsPeakOf.congr {X : Type*} [TopologicalSpace X] {f g : X → ℝ} {S : Set X} {x : X}
    (h : IsPeakOf f S x) (e : EqOn f g S) : IsPeakOf g S x := by
  refine ⟨h.1, ?_⟩
  filter_upwards [h.2] with y hy hyS hne
  rw [← e hyS, ← e h.1]; exact hy hyS hne

/-- `(alpha, beta)` is a peak of the log-likelihood if and only if `alpha` is the best scale at
`beta` and `beta` is a peak of the curve. -/
theorem isPeak_iff_curve {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hs : ∃ row ∈ rows, row.Says) {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) :
    IsPeak rows alpha beta ↔
      (∀ a, 0 < a → logLik rows a beta ≤ logLik rows alpha beta) ∧
        IsPeakOf (bestLik rows) (bestShapes rows) beta := by
  have hl : 0 < alpha ^ (-beta) := rpow_pos_of_pos ha _
  have hR := ridgeSet_rateLik h hs
  have key := isPeak_iff isOpen_Ioi isOpen_Ioi (continuousOn_rateLik h) (hasRidge_rateLik h hs)
    (b := beta) (a := alpha ^ (-beta))
  rw [hR] at key
  rw [isPeak_iff_rate ha hb]
  refine key.trans ⟨?_, ?_⟩
  · rintro ⟨hbR, he, hp⟩
    refine ⟨fun a ha' => ?_, hp.congr (curve_rateLik h hs)⟩
    rw [← hR] at hbR
    have h1 := (ridge_spec hbR.2).le (a' := a ^ (-beta)) (rpow_pos_of_pos ha' _)
    rw [← he] at h1
    simpa only [rateLik, scaleAt_rate ha' hb, scaleAt_rate ha hb] using h1
  · rintro ⟨hmax, hp⟩
    have hbR := hp.1
    refine ⟨hbR, ?_, hp.congr (curve_rateLik h hs).symm⟩
    rw [← hR] at hbR
    have hr := ridge_spec hbR.2
    by_contra hne
    have h1 := hr.lt (a' := alpha ^ (-beta)) hl hne
    have h2 := hmax _ (scaleAt_pos (beta := beta) hr.1)
    unfold rateLik at h1
    rw [scaleAt_rate ha hb] at h1
    exact absurd h2 (not_le.mpr h1)

/-- **The peaks of a Weibull are those of one curve.** Let the rows be legal, and let some row say
something. Then the peaks of the log-likelihood in the scale and the shape are one to one with the
peaks of the curve in the shape alone: each peak goes to its shape, no two have the same, and every
peak of the curve is the shape of one. -/
theorem peaks_of_curve {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hs : ∃ row ∈ rows, row.Says) :
    BijOn Prod.snd {p : ℝ × ℝ | IsPeak rows p.1 p.2}
      {beta | IsPeakOf (bestLik rows) (bestShapes rows) beta} := by
  refine ⟨?_, ?_, ?_⟩
  · intro p hp
    exact ((isPeak_iff_curve h hs hp.1 hp.2.1).mp hp).2
  · rintro ⟨a, b⟩ hp ⟨a', b'⟩ hp' (rfl : b = b')
    have ha : 0 < a := hp.1
    have ha' : 0 < a' := hp'.1
    have hb : 0 < b := hp.2.1
    have hr : ∀ x, 0 < x → IsPeak rows x b → x ^ (-b) = bestAt (rateLik rows) (Ioi 0) b :=
      fun x hx hpx => ((isPeak_iff isOpen_Ioi isOpen_Ioi (continuousOn_rateLik h)
        (hasRidge_rateLik h hs)).mp ((isPeak_iff_rate hx hb).mp hpx)).2.1
    have e : a ^ (-b) = a' ^ (-b) := (hr a ha hp).trans (hr a' ha' hp').symm
    have e' : a = a' := by rw [← scaleAt_rate ha hb, e, scaleAt_rate ha' hb]
    rw [e']
  · intro beta hbeta
    obtain ⟨hb, alpha, ha, hmax⟩ := hbeta.1
    exact ⟨(alpha, beta), (isPeak_iff_curve h hs ha hb).mpr ⟨hmax, hbeta⟩, rfl⟩

/-- So there are as many peaks of the one as of the other. -/
theorem count_peaks_of_curve {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hs : ∃ row ∈ rows, row.Says) :
    {p : ℝ × ℝ | IsPeak rows p.1 p.2}.encard =
      {beta | IsPeakOf (bestLik rows) (bestShapes rows) beta}.encard := by
  have hp := peaks_of_curve h hs
  rw [← hp.image_eq, hp.injOn.encard_image]

end Surpyval

#print axioms Surpyval.isPeak_iff_rate
#print axioms Surpyval.peaks_of_curve
#print axioms Surpyval.count_peaks_of_curve
