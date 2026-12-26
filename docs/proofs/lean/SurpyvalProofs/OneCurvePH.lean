import SurpyvalProofs.Covariates
import SurpyvalProofs.LogRate
import SurpyvalProofs.Between
import SurpyvalProofs.RidgeConcave

/-!
# The peaks of a Weibull regression are those of one curve

`ph_peaks_of_curve`, for any number of covariates, any mix of failures, units still running, units
found failed and ranges, and late entry, but no right truncation: the peaks of the log-likelihood in the
scale, the shape and all the coefficients are one to one with those of a curve in the shape alone, the
highest log-likelihood that each shape can have. This is Theorem 2 (a) with Theorem 1 (b) of
`docs/proofs/ph_one_curve.rst`. The covariates have to have full rank (`FullRank`): else the
log-likelihood is level along a line, and there is no peak at all.
-/

open Real Set Filter Topology Matrix

namespace Surpyval

variable {p : ℕ}

/-- The covariates, with a 1 in front, of the rows that say something: no mix of them, but the empty
one, is 0 for every such row. -/
def FullRank (rows : List (PHRow p)) : Prop :=
  ∀ (c : ℝ) (kappa : Fin p → ℝ), (∀ r ∈ rows, r.row.Says → c + kappa ⬝ᵥ r.z = 0) →
    c = 0 ∧ kappa = 0

/-- The shapes at which some scale and coefficients are the best. -/
def bestPHShapes (rows : List (PHRow p)) : Set ℝ :=
  {beta | 0 < beta ∧ ∃ alpha gamma, 0 < alpha ∧ ∀ a g, 0 < a →
    phLogLik rows a beta g ≤ phLogLik rows alpha beta gamma}

/-- The curve: the highest log-likelihood (the least upper bound) of the regressions with the shape
`beta`. -/
noncomputable def bestPHLik (rows : List (PHRow p)) (beta : ℝ) : ℝ :=
  sSup {y | ∃ a g, 0 < a ∧ y = phLogLik rows a beta g}

/-! ## The log rate and the coefficients in one -/

/-- The log-likelihood in the shape `b` and `k`, the log of the rate and the coefficients. -/
noncomputable def linLik (rows : List (PHRow p)) (b : ℝ) (k : ℝ × (Fin p → ℝ)) : ℝ :=
  (rows.map fun r => r.row.inLogRate b (k.1 + k.2 ⬝ᵥ r.z)).sum

lemma phScale_rate {b : ℝ} (u : ℝ) (gamma z : Fin p → ℝ) :
    phScale (scaleAt b (exp u)) b gamma z = scaleAt b (exp (u + gamma ⬝ᵥ z)) := by
  rw [phScale, scaleAt, scaleAt, ← exp_mul, ← exp_mul, ← exp_add]
  congr 1; ring

lemma phLogLik_rate (rows : List (PHRow p)) (b u : ℝ) (gamma : Fin p → ℝ) :
    phLogLik rows (scaleAt b (exp u)) b gamma = linLik rows b (u, gamma) := by
  simp only [phLogLik, linLik, Row.inLogRate, phScale_rate]

/-- The log of the rate of a scale. -/
noncomputable def logRate (alpha b : ℝ) : ℝ := -b * log alpha

lemma scaleAt_logRate {alpha b : ℝ} (ha : 0 < alpha) (hb : 0 < b) :
    scaleAt b (exp (logRate alpha b)) = alpha := by
  rw [scaleAt, ← exp_mul, logRate, show -b * log alpha * (-1 / b) = log alpha by field_simp,
    exp_log ha]

lemma logRate_scaleAt {b : ℝ} (hb : 0 < b) (u : ℝ) : logRate (scaleAt b (exp u)) b = u := by
  rw [logRate, scaleAt, ← exp_mul, log_exp]; field_simp

lemma phLogLik_eq (rows : List (PHRow p)) {alpha b : ℝ} (ha : 0 < alpha) (hb : 0 < b)
    (gamma : Fin p → ℝ) : phLogLik rows alpha b gamma = linLik rows b (logRate alpha b, gamma) := by
  rw [← phLogLik_rate, scaleAt_logRate ha hb]

/-- It is continuous in the shape, the log rate and the coefficients at once. -/
lemma continuousOn_linLik {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) :
    ContinuousOn (fun q : ℝ × (ℝ × (Fin p → ℝ)) => linLik rows q.1 q.2) (Ioi 0 ×ˢ univ) := by
  intro q hq
  have hb : 0 < q.1 := hq.1
  refine ContinuousAt.continuousWithinAt ?_
  induction rows with
  | nil => simpa [linLik] using continuousAt_const
  | cons r rows ih =>
    have h1 : ContinuousAt (fun q : ℝ × (ℝ × (Fin p → ℝ)) =>
        r.row.inLogRate q.1 (q.2.1 + q.2.2 ⬝ᵥ r.z)) q := by
      have hd : Continuous (fun q : ℝ × (ℝ × (Fin p → ℝ)) => q.2.2 ⬝ᵥ r.z) := by
        unfold dotProduct; fun_prop
      have hm : ContinuousAt (fun q : ℝ × (ℝ × (Fin p → ℝ)) =>
          (q.1, exp (q.2.1 + q.2.2 ⬝ᵥ r.z))) q := by
        refine ContinuousAt.prodMk continuousAt_fst (Continuous.continuousAt ?_)
        exact continuous_exp.comp ((continuous_fst.comp continuous_snd).add hd)
      exact ContinuousAt.comp (f := fun q : ℝ × (ℝ × (Fin p → ℝ)) =>
          (q.1, exp (q.2.1 + q.2.2 ⬝ᵥ r.z))) (x := q)
        (g := fun p : ℝ × ℝ => r.row.logLik (scaleAt p.1 p.2) p.1)
        (analyticAt_row (h r List.mem_cons_self) hb (exp_pos _)).continuousAt hm
    have h2 := ih fun r hr => h r (List.mem_cons_of_mem _ hr)
    refine (h1.add h2).congr (Eventually.of_forall fun q => ?_)
    simp only [linLik, List.map_cons, List.sum_cons, Pi.add_apply]

/-- **Strictly concave.** At each shape the log-likelihood is strictly concave in the log rate and all
the coefficients together. -/
theorem strictConcave_linLik {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hr : ∀ r ∈ rows, r.row.r = ⊤) (hf : FullRank rows) {b : ℝ} (hb : 0 < b) :
    StrictConcaveOn ℝ univ (linLik rows b) := by
  refine ⟨convex_univ, fun k _ k' _ hne s t hs ht hst => ?_⟩
  -- some row that says something has two different rates there
  have hex : ∃ r ∈ rows, r.row.Says ∧ k.1 + k.2 ⬝ᵥ r.z ≠ k'.1 + k'.2 ⬝ᵥ r.z := by
    by_contra hcon
    push Not at hcon
    obtain ⟨h1, h2⟩ := hf (k.1 - k'.1) (k.2 - k'.2) fun r hrr hs => by
      rw [sub_dotProduct]; linarith [hcon r hrr hs]
    exact hne (Prod.ext (sub_eq_zero.mp h1) (sub_eq_zero.mp h2))
  have lin : ∀ z : Fin p → ℝ, (s • k + t • k').1 + (s • k + t • k').2 ⬝ᵥ z =
      s • (k.1 + k.2 ⬝ᵥ z) + t • (k'.1 + k'.2 ⬝ᵥ z) := by
    intro z
    simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, add_dotProduct,
      smul_dotProduct, smul_eq_mul]
    ring
  have le : ∀ r ∈ rows, s * r.row.inLogRate b (k.1 + k.2 ⬝ᵥ r.z) +
      t * r.row.inLogRate b (k'.1 + k'.2 ⬝ᵥ r.z) ≤
      r.row.inLogRate b ((s • k + t • k').1 + (s • k + t • k').2 ⬝ᵥ r.z) := by
    intro r hrr
    rw [lin]
    exact (row_log_rate (h r hrr) (hr r hrr) hb).1.2 (mem_univ _) (mem_univ _) hs.le ht.le hst
  have lt : ∃ r ∈ rows, s * r.row.inLogRate b (k.1 + k.2 ⬝ᵥ r.z) +
      t * r.row.inLogRate b (k'.1 + k'.2 ⬝ᵥ r.z) <
      r.row.inLogRate b ((s • k + t • k').1 + (s • k + t • k').2 ⬝ᵥ r.z) := by
    obtain ⟨r, hrr, hsays, hd⟩ := hex
    refine ⟨r, hrr, ?_⟩
    rw [lin]
    exact ((row_log_rate (h r hrr) (hr r hrr) hb).2 hsays).2 (mem_univ _) (mem_univ _) hd hs ht hst
  have e : s • linLik rows b k + t • linLik rows b k' =
      (rows.map fun r => s * r.row.inLogRate b (k.1 + k.2 ⬝ᵥ r.z) +
        t * r.row.inLogRate b (k'.1 + k'.2 ⬝ᵥ r.z)).sum := by
    simp only [linLik, smul_eq_mul, List.sum_map_add, List.sum_map_mul_left]
  rw [e]
  exact List.sum_lt_sum _ _ le lt

/-! ## From one set of numbers to the other -/

/-- A map that is one to one, with a continuous way back, takes peaks to peaks. -/
lemma IsPeakOf.map {X Y : Type*} [TopologicalSpace X] [TopologicalSpace Y] {F : X → ℝ} {G : Y → ℝ}
    {S : Set X} {T : Set Y} {f : X → Y} {g : Y → X} {x : X} (h : IsPeakOf F S x) (hf : MapsTo f S T)
    (hg : MapsTo g T S) (hgf : ∀ x ∈ S, g (f x) = x) (hfg : ∀ y ∈ T, f (g y) = y)
    (e : ∀ x ∈ S, G (f x) = F x) (hc : ContinuousAt g (f x)) : IsPeakOf G T (f x) := by
  refine ⟨hf h.1, ?_⟩
  have h1 : Tendsto g (𝓝 (f x)) (𝓝 x) := by
    have h2 := hc.tendsto
    rwa [hgf x h.1] at h2
  filter_upwards [h1.eventually h.2] with y hy hyT hne
  have h3 := hy (hg hyT) (fun he => hne (by rw [← he, hfg y hyT]))
  rwa [← e _ (hg hyT), hfg y hyT, ← e _ h.1] at h3

/-- **From the scale to the log rate and back.** `(alpha, beta, gamma)` is a peak if and only if
`(beta, (-beta * log alpha, gamma))` is a peak of the log-likelihood in the shape, the log rate and the
coefficients. -/
theorem isPHPeak_iff_logRate {rows : List (PHRow p)} {alpha beta : ℝ} {gamma : Fin p → ℝ}
    (ha : 0 < alpha) (hb : 0 < beta) :
    IsPHPeak rows alpha beta gamma ↔
      IsPeakOf (fun q : ℝ × (ℝ × (Fin p → ℝ)) => linLik rows q.1 q.2) (Ioi 0 ×ˢ univ)
        (beta, (logRate alpha beta, gamma)) := by
  let F : ℝ × ℝ × (Fin p → ℝ) → ℝ := fun q => phLogLik rows q.1 q.2.1 q.2.2
  let T : Set (ℝ × ℝ × (Fin p → ℝ)) := {q | 0 < q.1 ∧ 0 < q.2.1}
  let f : ℝ × ℝ × (Fin p → ℝ) → ℝ × (ℝ × (Fin p → ℝ)) := fun q => (q.2.1, (logRate q.1 q.2.1, q.2.2))
  let g : ℝ × (ℝ × (Fin p → ℝ)) → ℝ × ℝ × (Fin p → ℝ) := fun q =>
    (scaleAt q.1 (exp q.2.1), q.1, q.2.2)
  have hf : MapsTo f T (Ioi 0 ×ˢ univ) := fun q hq => ⟨hq.2, mem_univ _⟩
  have hg : MapsTo g (Ioi 0 ×ˢ univ) T := fun q hq => ⟨scaleAt_pos (exp_pos _), hq.1⟩
  have hgf : ∀ q ∈ T, g (f q) = q := fun q hq => by
    simp only [f, g, scaleAt_logRate hq.1 hq.2]
  have hfg : ∀ q ∈ (Ioi (0:ℝ) ×ˢ univ : Set (ℝ × (ℝ × (Fin p → ℝ)))), f (g q) = q := fun q hq => by
    simp only [f, g, logRate_scaleAt hq.1]
  have e : ∀ q ∈ T, linLik rows (f q).1 (f q).2 = F q := fun q hq =>
    (phLogLik_eq rows hq.1 hq.2 q.2.2).symm
  have hT : IsPHPeak rows alpha beta gamma ↔ IsPeakOf F T (alpha, beta, gamma) := by
    constructor
    · rintro ⟨-, -, hev⟩
      refine ⟨⟨ha, hb⟩, ?_⟩
      filter_upwards [hev] with q hq _ hne using hq hne
    · rintro ⟨-, hev⟩
      refine ⟨ha, hb, ?_⟩
      have o1 : ∀ᶠ q : ℝ × ℝ × (Fin p → ℝ) in 𝓝 (alpha, beta, gamma), 0 < q.1 :=
        continuousAt_fst.eventually_const_lt ha
      have o2 : ∀ᶠ q : ℝ × ℝ × (Fin p → ℝ) in 𝓝 (alpha, beta, gamma), 0 < q.2.1 :=
        (continuous_fst.comp continuous_snd).continuousAt.eventually_const_lt hb
      filter_upwards [hev, o1, o2] with q hq h1 h2 hne using hq ⟨h1, h2⟩ hne
  have cg : ContinuousAt g (f (alpha, beta, gamma)) := by
    have h1 : ContinuousAt (fun q : ℝ × (ℝ × (Fin p → ℝ)) => scaleAt q.1 (exp q.2.1))
        (f (alpha, beta, gamma)) :=
      ContinuousAt.rpow (f := fun q : ℝ × (ℝ × (Fin p → ℝ)) => exp q.2.1)
        (g := fun q : ℝ × (ℝ × (Fin p → ℝ)) => -1 / q.1) (by fun_prop)
        (continuousAt_const.div continuousAt_fst hb.ne') (Or.inl (exp_pos _).ne')
    exact h1.prodMk (continuousAt_fst.prodMk (by fun_prop))
  have cf : ContinuousAt f (g (f (alpha, beta, gamma))) := by
    rw [hgf _ ⟨ha, hb⟩]
    have h1 : ContinuousAt (fun q : ℝ × ℝ × (Fin p → ℝ) => logRate q.1 q.2.1) (alpha, beta, gamma) := by
      have h2 : ContinuousAt (fun q : ℝ × ℝ × (Fin p → ℝ) => -q.2.1) (alpha, beta, gamma) := by
        fun_prop
      exact h2.mul (continuousAt_fst.log ha.ne')
    exact ContinuousAt.prodMk (by fun_prop) (h1.prodMk (by fun_prop))
  rw [hT]
  constructor
  · intro h
    exact h.map (G := fun q : ℝ × (ℝ × (Fin p → ℝ)) => linLik rows q.1 q.2) hf hg hgf hfg e cg
  · intro h
    have h1 := IsPeakOf.map (G := F) (x := f (alpha, beta, gamma)) h hg hf hfg hgf
      (fun q hq => by rw [← e _ (hg hq), hfg q hq]) cf
    rwa [hgf _ ⟨ha, hb⟩] at h1

/-! ## The curve -/

/-- At a shape with a best regression the curve is the log-likelihood there. -/
lemma bestPHLik_eq {rows : List (PHRow p)} {alpha beta : ℝ} {gamma : Fin p → ℝ} (ha : 0 < alpha)
    (h : ∀ a g, 0 < a → phLogLik rows a beta g ≤ phLogLik rows alpha beta gamma) :
    bestPHLik rows beta = phLogLik rows alpha beta gamma := by
  refine IsGreatest.csSup_eq ⟨⟨alpha, gamma, ha, rfl⟩, ?_⟩
  rintro _ ⟨a, g, ha', rfl⟩
  exact h a g ha'

/-- A best regression at a shape is a highest point in the log rate and the coefficients. -/
lemma highest_iff {rows : List (PHRow p)} {alpha beta : ℝ} {gamma : Fin p → ℝ} (ha : 0 < alpha)
    (hb : 0 < beta) : Highest (linLik rows beta) univ (logRate alpha beta, gamma) ↔
      ∀ a g, 0 < a → phLogLik rows a beta g ≤ phLogLik rows alpha beta gamma := by
  constructor
  · intro h a g ha'
    rw [phLogLik_eq rows ha' hb, phLogLik_eq rows ha hb]
    exact h.2 _ (mem_univ _)
  · intro h
    refine ⟨mem_univ _, fun k _ => ?_⟩
    have h1 := h (scaleAt beta (exp k.1)) k.2 (scaleAt_pos (exp_pos _))
    rwa [phLogLik_rate, phLogLik_eq rows ha hb] at h1

lemma curveSet_linLik (rows : List (PHRow p)) :
    curveSet (linLik rows) (Ioi 0) univ = bestPHShapes rows := by
  ext beta
  constructor
  · rintro ⟨hb, k, hk⟩
    refine ⟨hb, scaleAt beta (exp k.1), k.2, scaleAt_pos (exp_pos _), ?_⟩
    refine (highest_iff (scaleAt_pos (exp_pos _)) hb).mp ?_
    rw [logRate_scaleAt hb]; exact hk
  · rintro ⟨hb, alpha, gamma, ha, hmax⟩
    exact ⟨hb, _, (highest_iff ha hb).mpr hmax⟩

lemma highCurve_linLik (rows : List (PHRow p)) :
    EqOn (highCurve (linLik rows) univ) (bestPHLik rows) (bestPHShapes rows) := by
  rintro beta ⟨hb, alpha, gamma, ha, hmax⟩
  have h1 := (highest_iff ha hb).mpr hmax
  have h2 := highestAt_spec ⟨_, h1⟩
  rw [bestPHLik_eq ha hmax, phLogLik_eq rows ha hb]
  exact le_antisymm (h1.2 _ h2.1) (h2.2 _ h1.1)

lemma isPeakOf_congr {X : Type*} [TopologicalSpace X] {f g : X → ℝ} {S : Set X} {x : X}
    (e : EqOn f g S) (h : IsPeakOf f S x) : IsPeakOf g S x := by
  refine ⟨h.1, ?_⟩
  filter_upwards [h.2] with y hy hyS hne
  rw [← e hyS, ← e h.1]; exact hy hyS hne

/-- `(alpha, beta, gamma)` is a peak if and only if `alpha` and `gamma` are the best at `beta`, and
`beta` is a peak of the curve. -/
theorem isPHPeak_iff_curve {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hr : ∀ r ∈ rows, r.row.r = ⊤) (hf : FullRank rows) {alpha beta : ℝ} {gamma : Fin p → ℝ}
    (ha : 0 < alpha) (hb : 0 < beta) :
    IsPHPeak rows alpha beta gamma ↔
      (∀ a g, 0 < a → phLogLik rows a beta g ≤ phLogLik rows alpha beta gamma) ∧
        IsPeakOf (bestPHLik rows) (bestPHShapes rows) beta := by
  have H : ∀ b ∈ Ioi (0:ℝ), StrictConcaveOn ℝ univ (linLik rows b) := fun b hb =>
    strictConcave_linLik h hr hf hb
  have key := isPeak_iff_highCurve isOpen_Ioi isOpen_univ (continuousOn_linLik h) H
    (b := beta) (k := (logRate alpha beta, gamma))
  rw [curveSet_linLik] at key
  rw [isPHPeak_iff_logRate ha hb, key]
  constructor
  · rintro ⟨hbR, he, hp⟩
    refine ⟨(highest_iff ha hb).mp ?_, isPeakOf_congr (highCurve_linLik rows) hp⟩
    rw [he]
    rw [← curveSet_linLik] at hbR
    exact highestAt_spec hbR.2
  · rintro ⟨hmax, hp⟩
    have h1 := (highest_iff ha hb).mpr hmax
    exact ⟨hp.1, (Highest.unique (H beta hb) h1 (highestAt_spec ⟨_, h1⟩)).symm,
      isPeakOf_congr (highCurve_linLik rows).symm hp⟩

/-- **The peaks of a Weibull regression are those of one curve.** Let the rows be legal, let no window
have an end (no right truncation; late entry is allowed), and let the covariates have full rank. Then
the peaks of the log-likelihood in the scale, the shape and the coefficients are one to one with the
peaks of the curve in the shape alone: each peak goes to its shape, no two have the same, and every peak
of the curve is the shape of one. -/
theorem ph_peaks_of_curve {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hr : ∀ r ∈ rows, r.row.r = ⊤) (hf : FullRank rows) :
    BijOn (fun q : ℝ × ℝ × (Fin p → ℝ) => q.2.1) {q | IsPHPeak rows q.1 q.2.1 q.2.2}
      {beta | IsPeakOf (bestPHLik rows) (bestPHShapes rows) beta} := by
  refine ⟨?_, ?_, ?_⟩
  · intro q hq
    exact ((isPHPeak_iff_curve h hr hf hq.1 hq.2.1).mp hq).2
  · rintro ⟨a, b, g⟩ hq ⟨a', b', g'⟩ hq' (rfl : b = b')
    have ha : 0 < a := hq.1
    have ha' : 0 < a' := hq'.1
    have hb : 0 < b := hq.2.1
    have h1 := (highest_iff ha hb).mpr ((isPHPeak_iff_curve h hr hf ha hb).mp hq).1
    have h2 := (highest_iff ha' hb).mpr ((isPHPeak_iff_curve h hr hf ha' hb).mp hq').1
    have e := Highest.unique (strictConcave_linLik h hr hf hb) h2 h1
    have e1 : logRate a b = logRate a' b := congrArg Prod.fst e
    have e2 : g = g' := congrArg Prod.snd e
    have e3 : a = a' := by rw [← scaleAt_logRate ha hb, e1, scaleAt_logRate ha' hb]
    rw [e2, e3]
  · intro beta hbeta
    obtain ⟨hb, alpha, gamma, ha, hmax⟩ := hbeta.1
    exact ⟨(alpha, beta, gamma), (isPHPeak_iff_curve h hr hf ha hb).mpr ⟨hmax, hbeta⟩, rfl⟩

/-- So there are as many peaks of the one as of the other. -/
theorem count_ph_peaks_of_curve {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hr : ∀ r ∈ rows, r.row.r = ⊤) (hf : FullRank rows) :
    {q : ℝ × ℝ × (Fin p → ℝ) | IsPHPeak rows q.1 q.2.1 q.2.2}.encard =
      {beta | IsPeakOf (bestPHLik rows) (bestPHShapes rows) beta}.encard := by
  have hp := ph_peaks_of_curve h hr hf
  rw [← hp.image_eq, hp.injOn.encard_image]

end Surpyval

#print axioms Surpyval.strictConcave_linLik
#print axioms Surpyval.isPHPeak_iff_logRate
#print axioms Surpyval.ph_peaks_of_curve
#print axioms Surpyval.count_ph_peaks_of_curve
