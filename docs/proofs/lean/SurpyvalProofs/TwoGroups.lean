import SurpyvalProofs.OneCurve

/-!
# Two inspected groups: when there are two peaks, and that they are equal

Theorem 1 of `docs/proofs/equal_peaks.rst`. Group A is watched from new and looked at once, at the age
`y`. Group B was working at the age `l` when it joined and was looked at once, at `x`. In both, some units
had failed and some had not.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## A function that climbs up to one place and falls after it -/

/-- `f` climbs strictly on the numbers above 0 up to `c`, and falls strictly after it. -/
def Hill (f : ℝ → ℝ) (c : ℝ) : Prop := StrictMonoOn f (Ioc 0 c) ∧ StrictAntiOn f (Ici c)

lemma Hill.lt {f : ℝ → ℝ} {c z : ℝ} (h : Hill f c) (hc : 0 < c) (hz : 0 < z) (hne : z ≠ c) : f z < f c := by
  rcases lt_or_gt_of_ne hne with h1 | h1
  · exact h.1 ⟨hz, h1.le⟩ ⟨hc, le_rfl⟩ h1
  · exact h.2 (mem_Ici.mpr le_rfl) h1.le h1

lemma Hill.le {f : ℝ → ℝ} {c z : ℝ} (h : Hill f c) (hc : 0 < c) (hz : 0 < z) : f z ≤ f c := by
  rcases eq_or_ne z c with rfl | hne
  · exact le_rfl
  · exact (h.lt hc hz hne).le

/-- **Nearer to the ratio is higher.** `F` and `G` climb up to `cF` and `cG`. If `cF / cG` is `q` or more
and `q` is more than `p`, then every value of `F (p z) + G z` is less than some value of `F (q z) + G z`. -/
lemma Hill.nearer {F G : ℝ → ℝ} {cF cG p q z : ℝ} (hF : Hill F cF) (hG : Hill G cG) (hcF : 0 < cF)
    (hcG : 0 < cG) (hp : 0 < p) (hpq : p < q) (hq : q * cG ≤ cF) (hz : 0 < z) :
    ∃ w, 0 < w ∧ F (p * z) + G z < F (q * w) + G w := by
  have hq0 : 0 < q := hp.trans hpq
  rcases lt_or_ge z cG with h1 | h1
  · -- both climb still
    refine ⟨cG, hcG, add_lt_add_of_le_of_lt ?_ (hG.lt hcG hz h1.ne)⟩
    refine (hF.1 ⟨by positivity, ?_⟩ ⟨by positivity, hq⟩ ?_).le
    · nlinarith
    · nlinarith
  · rcases le_or_gt (q * z) cF with h2 | h2
    · refine ⟨z, hz, add_lt_add_of_lt_of_le ?_ le_rfl⟩
      exact hF.1 ⟨by positivity, by nlinarith⟩ ⟨by positivity, h2⟩ (by nlinarith)
    · -- `F` has its highest value nearer to the start
      have hw : cF / q < z := by rw [div_lt_iff₀ hq0]; linarith
      have hw' : cG ≤ cF / q := by rw [le_div_iff₀ hq0]; linarith
      refine ⟨cF / q, by positivity, ?_⟩
      rw [mul_div_cancel₀ _ hq0.ne']
      exact add_lt_add_of_le_of_lt (hF.le hcF (by positivity)) (hG.2 hw' h1 hw)

/-- For each ratio there is a best `z`. -/
lemma Hill.best {F G : ℝ → ℝ} {cF cG p : ℝ} (hF : Hill F cF) (hG : Hill G cG) (hcF : 0 < cF)
    (hcG : 0 < cG) (hp : 0 < p) (kF : ContinuousOn F (Ioi 0)) (kG : ContinuousOn G (Ioi 0)) :
    ∃ w, 0 < w ∧ ∀ z, 0 < z → F (p * z) + G z ≤ F (p * w) + G w := by
  set lo := min cG (cF / p) with hlo
  set hi := max cG (cF / p) with hhi
  have h0 : 0 < lo := lt_min hcG (by positivity)
  have hlh : lo ≤ hi := min_le_max
  have hcont : ContinuousOn (fun z => F (p * z) + G z) (Icc lo hi) := by
    refine ContinuousOn.add ?_ (kG.mono fun z hz => lt_of_lt_of_le h0 hz.1)
    exact kF.comp (by fun_prop) fun z hz => mul_pos hp (lt_of_lt_of_le h0 hz.1)
  obtain ⟨w, hw, hmax⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr hlh) hcont
  refine ⟨w, lt_of_lt_of_le h0 hw.1, fun z hz => ?_⟩
  have key : ∀ v ∈ Icc lo hi, F (p * v) + G v ≤ F (p * w) + G w := fun v hv => hmax hv
  rcases lt_or_ge z lo with h1 | h1
  · refine le_trans (add_le_add ?_ ?_) (key lo ⟨le_rfl, hlh⟩)
    · have h2 : p * lo ≤ cF := by
        have := min_le_right cG (cF / p)
        calc p * lo ≤ p * (cF / p) := by gcongr
          _ = cF := mul_div_cancel₀ _ hp.ne'
      exact (hF.1 ⟨by positivity, by nlinarith⟩ ⟨by positivity, h2⟩ (by nlinarith)).le
    · exact (hG.1 ⟨hz, h1.le.trans (min_le_left _ _)⟩ ⟨h0, min_le_left _ _⟩ h1).le
  · rcases le_or_gt z hi with h2 | h2
    · exact key z ⟨h1, h2⟩
    · refine le_trans (add_le_add ?_ ?_) (key hi ⟨hlh, le_rfl⟩)
      · have h3 : cF ≤ p * hi := by
          have := le_max_right cG (cF / p)
          calc cF = p * (cF / p) := (mul_div_cancel₀ _ hp.ne').symm
            _ ≤ p * hi := by gcongr
        exact (hF.2 h3 (h3.trans (by nlinarith) : cF ≤ p * z) (by nlinarith)).le
      · exact (hG.2 (mem_Ici.mpr (le_max_left _ _)) (mem_Ici.mpr ((le_max_left _ _).trans h2.le)) h2).le

/-! ## One group looked at once -/

/-- The log-likelihood of `f` units failed and `s` still working when the hazard that the group went
through is `z`. -/
noncomputable def groupLik (f s z : ℝ) : ℝ := f * log (1 - exp (-z)) - s * z

/-- The hazard at which the share that failed is the share seen. -/
noncomputable def groupTop (f s : ℝ) : ℝ := log ((f + s) / s)

lemma groupTop_pos {f s : ℝ} (hf : 0 < f) (hs : 0 < s) : 0 < groupTop f s :=
  log_pos (by rw [lt_div_iff₀ hs]; linarith)

lemma exp_groupTop {f s : ℝ} (hf : 0 < f) (hs : 0 < s) : exp (groupTop f s) = (f + s) / s :=
  exp_log (by positivity)

lemma hasDeriv_groupLik {f s z : ℝ} (hz : 0 < z) :
    HasDerivAt (groupLik f s) (f * (exp (-z) / (1 - exp (-z))) - s) z := by
  have h1 : 0 < 1 - exp (-z) := by
    have : exp (-z) < 1 := exp_lt_one_iff.mpr (by linarith)
    linarith
  have h2 : HasDerivAt (fun z : ℝ => 1 - exp (-z)) (exp (-z)) z := by
    have h3 := ((hasDerivAt_id z).neg.exp).const_sub 1
    simpa using h3
  have h4 := ((h2.log h1.ne').const_mul f).sub ((hasDerivAt_id z).const_mul s)
  simp only [mul_one] at h4
  exact h4

lemma continuousOn_groupLik {f s : ℝ} : ContinuousOn (groupLik f s) (Ioi 0) :=
  fun _ hz => (hasDeriv_groupLik hz).continuousAt.continuousWithinAt

lemma slope_groupLik {f s z : ℝ} (hz : 0 < z) :
    f * (exp (-z) / (1 - exp (-z))) - s = ((f + s) - s * exp z) / (exp z - 1) := by
  have h1 : 1 < exp z := one_lt_exp_iff.mpr hz
  have h2 : exp z - 1 ≠ 0 := by linarith
  have h3 : 1 - exp (-z) = (exp z - 1) / exp z := by rw [exp_neg]; field_simp
  rw [h3, exp_neg]
  field_simp
  ring

/-- It climbs up to the hazard that gives the share seen, and falls after it. -/
lemma hill_groupLik {f s : ℝ} (hf : 0 < f) (hs : 0 < s) : Hill (groupLik f s) (groupTop f s) := by
  have hc := groupTop_pos hf hs
  have he := exp_groupTop hf hs
  constructor
  · apply strictMonoOn_of_deriv_pos (convex_Ioc _ _)
    · exact continuousOn_groupLik.mono fun z hz => hz.1
    · intro z hz
      rw [interior_Ioc] at hz
      rw [(hasDeriv_groupLik hz.1).deriv, slope_groupLik hz.1]
      have h1 : 1 < exp z := one_lt_exp_iff.mpr hz.1
      have h2 : exp z < (f + s) / s := he ▸ exp_lt_exp.mpr hz.2
      rw [lt_div_iff₀ hs] at h2
      exact div_pos (by linarith) (by linarith)
  · apply strictAntiOn_of_deriv_neg (convex_Ici _)
    · exact continuousOn_groupLik.mono fun z hz => lt_of_lt_of_le hc hz
    · intro z hz
      rw [interior_Ici] at hz
      have hz0 : 0 < z := hc.trans hz
      rw [(hasDeriv_groupLik hz0).deriv, slope_groupLik hz0]
      have h1 : 1 < exp z := one_lt_exp_iff.mpr hz0
      have h2 : (f + s) / s < exp z := he ▸ exp_lt_exp.mpr hz
      rw [div_lt_iff₀ hs] at h2
      exact div_neg_of_neg_of_pos (by linarith) (by linarith)

/-! ## The two groups as rows of data -/

/-- Group A: `f` failed by `y` and `s` still working then, watched from new. Group B: `f'` failed by `x`
and `s'` still working then, all of them working at `l` when they joined. -/
def twoGroups (y l x f s f' s' : ℝ) : List Row :=
  [⟨.failedBy y, 0, ⊤, f⟩, ⟨.running y, 0, ⊤, s⟩, ⟨.failedBy x, l, ⊤, f'⟩, ⟨.running x, l, ⊤, s'⟩]

section Groups

variable {y l x f s f' s' : ℝ}

lemma twoGroups_legal (hy : 0 < y) (hl : 0 < l) (hx : l < x) (hf : 0 < f) (hs : 0 < s) (hf' : 0 < f')
    (hs' : 0 < s') : ∀ row ∈ twoGroups y l x f s f' s', row.Legal := by
  intro row hrow
  simp only [twoGroups, List.mem_cons, List.not_mem_nil, or_false] at hrow
  rcases hrow with rfl | rfl | rfl | rfl
  · exact ⟨hf, le_rfl, hy, le_top⟩
  · exact ⟨hs, le_rfl, hy.le, WithTop.coe_lt_top _⟩
  · exact ⟨hf', hl.le, hx, le_top⟩
  · exact ⟨hs', hl.le, hx.le, WithTop.coe_lt_top _⟩

lemma twoGroups_says (hy : 0 < y) : ∃ row ∈ twoGroups y l x f s f' s', row.Says :=
  ⟨⟨.running y, 0, ⊤, s⟩, by simp [twoGroups], hy⟩

/-- The hazard of group B at the rate 1. -/
noncomputable def lateGap (l x b : ℝ) : ℝ := x ^ b - l ^ b

/-- `R(b)`: the ratio of the hazards that the two groups went through. -/
noncomputable def hazardRatio (y l x b : ℝ) : ℝ := y ^ b / lateGap l x b

lemma lateGap_pos (hl : 0 < l) (hx : l < x) {b : ℝ} (hb : 0 < b) : 0 < lateGap l x b :=
  sub_pos.mpr (rpow_lt_rpow hl.le hx hb)

lemma hazardRatio_pos (hy : 0 < y) (hl : 0 < l) (hx : l < x) {b : ℝ} (hb : 0 < b) :
    0 < hazardRatio y l x b := div_pos (rpow_pos_of_pos hy _) (lateGap_pos hl hx hb)

/-- The log-likelihood is that of the two groups, each at its own hazard. -/
lemma rateLik_twoGroups (hy : 0 < y) (hl : 0 < l) (hx : l < x) {b lam : ℝ} (hb : 0 < b)
    (hlam : 0 < lam) :
    rateLik (twoGroups y l x f s f' s') b lam =
      groupLik f s (y ^ b * lam) + groupLik f' s' (lateGap l x b * lam) := by
  have hx0 : 0 < x := hl.trans hx
  have e0 : surv (scaleAt b lam) b 0 = 1 := surv_zero hb
  have ey := surv_scaleAt hb hlam hy.le
  have el := surv_scaleAt hb hlam hl.le
  have ex := surv_scaleAt hb hlam hx0.le
  have hg : 0 < lateGap l x b * lam := mul_pos (lateGap_pos hl hx hb) hlam
  have h1 : 0 < 1 - exp (-(lateGap l x b * lam)) := by
    have : exp (-(lateGap l x b * lam)) < 1 := exp_lt_one_iff.mpr (by linarith)
    linarith
  have h2 : exp (-(l ^ b * lam)) - exp (-(x ^ b * lam)) =
      exp (-(l ^ b * lam)) * (1 - exp (-(lateGap l x b * lam))) := by
    rw [mul_sub, mul_one, ← exp_add]
    congr 2
    unfold lateGap; ring
  simp only [rateLik, logLik, twoGroups, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    Row.logLik, Row.seenChance, Row.windowChance]
  change f * (log (surv _ b 0 - surv _ b y) - log (surv _ b 0)) +
    (s * (log (surv _ b y) - log (surv _ b 0)) +
      (f' * (log (surv _ b l - surv _ b x) - log (surv _ b l)) +
        (s' * (log (surv _ b x) - log (surv _ b l)) + 0))) = _
  rw [e0, ey, el, ex, h2, log_mul (exp_ne_zero _) h1.ne', log_exp, log_exp, log_exp, log_one]
  unfold groupLik lateGap
  ring

lemma rateLik_twoGroups' (hy : 0 < y) (hl : 0 < l) (hx : l < x) {b lam : ℝ} (hb : 0 < b)
    (hlam : 0 < lam) :
    rateLik (twoGroups y l x f s f' s') b lam =
      groupLik f s (hazardRatio y l x b * (lateGap l x b * lam)) +
        groupLik f' s' (lateGap l x b * lam) := by
  rw [rateLik_twoGroups hy hl hx hb hlam]
  have := (lateGap_pos hl hx hb).ne'
  congr 2
  unfold hazardRatio; field_simp

/-- `k`: the log of the share of A still working, over that of B. -/
noncomputable def shareRatio (f s f' s' : ℝ) : ℝ := groupTop f s / groupTop f' s'

lemma shareRatio_pos (hf : 0 < f) (hs : 0 < s) (hf' : 0 < f') (hs' : 0 < s') :
    0 < shareRatio f s f' s' := div_pos (groupTop_pos hf hs) (groupTop_pos hf' hs')

/-- At every shape there is a best scale. -/
lemma twoGroups_best (hy : 0 < y) (hl : 0 < l) (hx : l < x) (hf : 0 < f) (hs : 0 < s) (hf' : 0 < f')
    (hs' : 0 < s') {b : ℝ} (hb : 0 < b) :
    ∃ alpha, 0 < alpha ∧ ∀ a, 0 < a →
      logLik (twoGroups y l x f s f' s') a b ≤ logLik (twoGroups y l x f s f' s') alpha b := by
  have hg := lateGap_pos hl hx hb
  obtain ⟨w, hw, hmax⟩ := (hill_groupLik hf hs).best (hill_groupLik hf' hs') (groupTop_pos hf hs)
    (groupTop_pos hf' hs') (hazardRatio_pos hy hl hx hb) continuousOn_groupLik continuousOn_groupLik
  refine ⟨scaleAt b (w / lateGap l x b), scaleAt_pos (by positivity), fun a ha => ?_⟩
  have hr : 0 < a ^ (-b) := rpow_pos_of_pos ha _
  have e1 := rateLik_twoGroups' (f := f) (s := s) (f' := f') (s' := s') hy hl hx hb hr
  have e2 := rateLik_twoGroups' (f := f) (s := s) (f' := f') (s' := s') hy hl hx hb
    (show 0 < w / lateGap l x b by positivity)
  rw [mul_div_cancel₀ _ hg.ne'] at e2
  unfold rateLik at e1 e2
  rw [scaleAt_rate ha hb] at e1
  rw [e1, e2]
  exact hmax _ (mul_pos hg hr)

lemma twoGroups_bestShapes (hy : 0 < y) (hl : 0 < l) (hx : l < x) (hf : 0 < f) (hs : 0 < s)
    (hf' : 0 < f') (hs' : 0 < s') : bestShapes (twoGroups y l x f s f' s') = Ioi 0 := by
  ext b
  exact ⟨fun h => h.1, fun hb => ⟨hb, twoGroups_best hy hl hx hf hs hf' hs' hb⟩⟩

/-- **The curve climbs while `R` moves towards `k`.** Of two shapes on the same side of `k`, the one whose
ratio is nearer to `k` is higher. -/
lemma twoGroups_nearer (hy : 0 < y) (hl : 0 < l) (hx : l < x) (hf : 0 < f) (hs : 0 < s)
    (hf' : 0 < f') (hs' : 0 < s') {b c : ℝ} (hb : 0 < b) (hc : 0 < c)
    (h : (hazardRatio y l x b < hazardRatio y l x c ∧ hazardRatio y l x c ≤ shareRatio f s f' s') ∨
      (hazardRatio y l x c < hazardRatio y l x b ∧ shareRatio f s f' s' ≤ hazardRatio y l x c)) :
    bestLik (twoGroups y l x f s f' s') b < bestLik (twoGroups y l x f s f' s') c := by
  have hcF := groupTop_pos hf hs
  have hcG := groupTop_pos hf' hs'
  have pb := hazardRatio_pos hy hl hx hb
  have pc := hazardRatio_pos hy hl hx hc
  have gb := lateGap_pos hl hx hb
  have gc := lateGap_pos hl hx hc
  obtain ⟨a, ha, hmax⟩ := twoGroups_best (f := f) (s := s) (f' := f') (s' := s') hy hl hx hf hs hf' hs' hb
  obtain ⟨a', ha', hmax'⟩ := twoGroups_best (f := f) (s := s) (f' := f') (s' := s') hy hl hx hf hs hf' hs' hc
  rw [bestLik_eq ha hmax, bestLik_eq ha' hmax']
  have hr : 0 < a ^ (-b) := rpow_pos_of_pos ha _
  have e := rateLik_twoGroups' (f := f) (s := s) (f' := f') (s' := s') hy hl hx hb hr
  unfold rateLik at e
  rw [scaleAt_rate ha hb] at e
  rw [e]
  have hz : 0 < lateGap l x b * a ^ (-b) := mul_pos gb hr
  set z := lateGap l x b * a ^ (-b) with hzdef
  suffices H : ∃ w, 0 < w ∧ groupLik f s (hazardRatio y l x b * z) + groupLik f' s' z <
      groupLik f s (hazardRatio y l x c * w) + groupLik f' s' w by
    obtain ⟨w, hw, hlt⟩ := H
    refine lt_of_lt_of_le hlt ?_
    have e2 := rateLik_twoGroups' (f := f) (s := s) (f' := f') (s' := s') hy hl hx hc
      (show 0 < w / lateGap l x c by positivity)
    rw [mul_div_cancel₀ _ gc.ne'] at e2
    rw [← e2]
    exact hmax' _ (scaleAt_pos (by positivity))
  rcases h with ⟨h1, h2⟩ | ⟨h1, h2⟩
  · refine (hill_groupLik hf hs).nearer (hill_groupLik hf' hs') hcF hcG pb h1 ?_ hz
    rwa [shareRatio, le_div_iff₀ hcG] at h2
  · -- the same with the two groups changed over
    obtain ⟨w, hw, hlt⟩ := (hill_groupLik hf' hs').nearer (hill_groupLik hf hs) hcG hcF
      (inv_pos.mpr pb) (inv_strictAnti₀ pc h1)
      (by rw [shareRatio, div_le_iff₀ hcG] at h2
          rw [inv_mul_le_iff₀ pc]; exact h2)
      (mul_pos pb hz)
    rw [inv_mul_cancel_left₀ pb.ne'] at hlt
    refine ⟨(hazardRatio y l x c)⁻¹ * w, by positivity, ?_⟩
    rw [mul_inv_cancel_left₀ pc.ne']
    linarith

/-! ## The shape of `R` -/

lemma hasDeriv_logRatio (hl : 0 < l) (hx : l < x) {b : ℝ} (hb : 0 < b) :
    HasDerivAt (fun b => b * log y - log (lateGap l x b))
      ((x ^ b * (log y - log x) - l ^ b * (log y - log l)) / lateGap l x b) b := by
  have hx0 : 0 < x := hl.trans hx
  have hg := lateGap_pos hl hx hb
  have h1 : HasDerivAt (lateGap l x) (x ^ b * log x - l ^ b * log l) b := by
    have := ((hasStrictDerivAt_const_rpow hx0 b).hasDerivAt).sub
      ((hasStrictDerivAt_const_rpow hl b).hasDerivAt)
    exact this
  have h2 := ((hasDerivAt_id b).mul_const (log y)).sub (h1.log hg.ne')
  refine h2.congr_deriv ?_
  have : lateGap l x b ≠ 0 := hg.ne'
  field_simp
  unfold lateGap
  ring

lemma log_hazardRatio (hy : 0 < y) (hl : 0 < l) (hx : l < x) {b : ℝ} (hb : 0 < b) :
    log (hazardRatio y l x b) = b * log y - log (lateGap l x b) := by
  unfold hazardRatio
  rw [log_div (rpow_pos_of_pos hy _).ne' (lateGap_pos hl hx hb).ne', log_rpow hy]

lemma hazardRatio_lt (hy : 0 < y) (hl : 0 < l) (hx : l < x) {b c : ℝ} (hb : 0 < b) (hc : 0 < c)
    (h : b * log y - log (lateGap l x b) < c * log y - log (lateGap l x c)) :
    hazardRatio y l x b < hazardRatio y l x c := by
  rw [← log_hazardRatio hy hl hx hb, ← log_hazardRatio hy hl hx hc] at h
  exact (log_lt_log_iff (hazardRatio_pos hy hl hx hb) (hazardRatio_pos hy hl hx hc)).mp h

/-- `R` falls where its slope is below 0. -/
lemma hazardRatio_anti (hy : 0 < y) (hl : 0 < l) (hx : l < x) {S : Set ℝ} (hS : Convex ℝ S)
    (h0 : S ⊆ Ioi 0)
    (h : ∀ b ∈ interior S, x ^ b * (log y - log x) < l ^ b * (log y - log l)) :
    StrictAntiOn (hazardRatio y l x) S := by
  have key : StrictAntiOn (fun b => b * log y - log (lateGap l x b)) S := by
    apply strictAntiOn_of_deriv_neg hS
    · exact fun b hb => (hasDeriv_logRatio hl hx (h0 hb)).continuousAt.continuousWithinAt
    · intro b hb
      have hb0 := h0 (interior_subset hb)
      rw [(hasDeriv_logRatio hl hx hb0).deriv]
      exact div_neg_of_neg_of_pos (sub_neg.mpr (h b hb)) (lateGap_pos hl hx hb0)
  exact fun b hb c hc hbc => hazardRatio_lt hy hl hx (h0 hc) (h0 hb) (key hb hc hbc)

/-- `R` climbs where its slope is above 0. -/
lemma hazardRatio_mono (hy : 0 < y) (hl : 0 < l) (hx : l < x) {S : Set ℝ} (hS : Convex ℝ S)
    (h0 : S ⊆ Ioi 0)
    (h : ∀ b ∈ interior S, l ^ b * (log y - log l) < x ^ b * (log y - log x)) :
    StrictMonoOn (hazardRatio y l x) S := by
  have key : StrictMonoOn (fun b => b * log y - log (lateGap l x b)) S := by
    apply strictMonoOn_of_deriv_pos hS
    · exact fun b hb => (hasDeriv_logRatio hl hx (h0 hb)).continuousAt.continuousWithinAt
    · intro b hb
      have hb0 := h0 (interior_subset hb)
      rw [(hasDeriv_logRatio hl hx hb0).deriv]
      exact div_pos (sub_pos.mpr (h b hb)) (lateGap_pos hl hx hb0)
  exact fun b hb c hc hbc => hazardRatio_lt hy hl hx (h0 hb) (h0 hc) (key hb hc hbc)

/-- `r = log (x / l) / log (y / x)`. -/
noncomputable def gapRatio (y l x : ℝ) : ℝ := log (x / l) / log (y / x)

/-- The shape at which `R` turns: `log (1 + r) / log (x / l)`. -/
noncomputable def turnShape (y l x : ℝ) : ℝ := log (1 + gapRatio y l x) / log (x / l)

/-- `K = (1 + r) ^ (1 + 1 / r) / r`: the least value of `R`. -/
noncomputable def leastRatio (y l x : ℝ) : ℝ :=
  (1 + gapRatio y l x) ^ (1 + 1 / gapRatio y l x) / gapRatio y l x

lemma gapRatio_pos (hl : 0 < l) (hx : l < x) (hxy : x < y) : 0 < gapRatio y l x :=
  div_pos (log_pos (by rwa [lt_div_iff₀ hl, one_mul]))
    (log_pos (by rwa [lt_div_iff₀ (hl.trans hx), one_mul]))

lemma turnShape_pos (hl : 0 < l) (hx : l < x) (hxy : x < y) : 0 < turnShape y l x :=
  div_pos (log_pos (by linarith [gapRatio_pos hl hx hxy])) (log_pos (by rwa [lt_div_iff₀ hl, one_mul]))

/-- At the turn, `(x / l) ^ b = 1 + r`. -/
lemma turn_eq (hl : 0 < l) (hx : l < x) (hxy : x < y) :
    (x / l) ^ turnShape y l x = 1 + gapRatio y l x := by
  have h1 : 0 < log (x / l) := log_pos (by rwa [lt_div_iff₀ hl, one_mul])
  have h2 := gapRatio_pos hl hx hxy
  rw [rpow_def_of_pos (div_pos (hl.trans hx) hl), turnShape, mul_div_cancel₀ _ h1.ne',
    exp_log (by linarith)]

lemma one_add_gapRatio (hl : 0 < l) (hx : l < x) (hxy : x < y) :
    (1 + gapRatio y l x) * (log y - log x) = log y - log l := by
  have hx0 := hl.trans hx
  have hy := hx0.trans hxy
  have h : 0 < log (y / x) := log_pos (by rwa [lt_div_iff₀ hx0, one_mul])
  unfold gapRatio
  rw [log_div hx0.ne' hl.ne', log_div hy.ne' hx0.ne'] at *
  field_simp
  ring

lemma hazardRatio_turn (hl : 0 < l) (hx : l < x) (hxy : x < y) :
    hazardRatio y l x (turnShape y l x) = leastRatio y l x := by
  have hx0 := hl.trans hx
  have hy := hx0.trans hxy
  have hr := gapRatio_pos hl hx hxy
  have ht := turn_eq hl hx hxy
  have h1 : 0 < log (x / l) := log_pos (by rwa [lt_div_iff₀ hl, one_mul])
  have h2 : 0 < log (y / x) := log_pos (by rwa [lt_div_iff₀ hx0, one_mul])
  set b := turnShape y l x with hb
  have hlb : 0 < l ^ b := rpow_pos_of_pos hl _
  have e1 : x ^ b = l ^ b * (1 + gapRatio y l x) := by
    rw [← ht, div_rpow hx0.le hl.le]; field_simp
  have e2 : y ^ b = l ^ b * (1 + gapRatio y l x) ^ (1 + 1 / gapRatio y l x) := by
    have e3 : (y / l) ^ b = (1 + gapRatio y l x) ^ (1 + 1 / gapRatio y l x) := by
      rw [← ht, ← rpow_mul (div_pos hx0 hl).le, rpow_def_of_pos (div_pos hy hl),
        rpow_def_of_pos (div_pos hx0 hl)]
      congr 1
      have e4 : log (y / l) = log (y / x) + log (x / l) := by
        rw [log_div hy.ne' hl.ne', log_div hy.ne' hx0.ne', log_div hx0.ne' hl.ne']; ring
      rw [e4]
      unfold gapRatio
      field_simp
      ring
    rw [← e3, div_rpow hy.le hl.le]; field_simp
  unfold hazardRatio lateGap leastRatio
  rw [e1, e2, show l ^ b * (1 + gapRatio y l x) - l ^ b = l ^ b * gapRatio y l x by ring,
    mul_div_mul_left _ _ hlb.ne']

/-- For `x < y`, `R` falls up to the turn. -/
lemma hazardRatio_falls (hl : 0 < l) (hx : l < x) (hxy : x < y) :
    StrictAntiOn (hazardRatio y l x) (Ioc 0 (turnShape y l x)) := by
  have hx0 := hl.trans hx
  refine hazardRatio_anti (hx0.trans hxy) hl hx (convex_Ioc _ _) (fun b hb => hb.1) ?_
  intro b hb
  rw [interior_Ioc] at hb
  have h1 : (x / l) ^ b < 1 + gapRatio y l x := by
    rw [← turn_eq hl hx hxy]
    exact rpow_lt_rpow_of_exponent_lt (by rwa [lt_div_iff₀ hl, one_mul]) hb.2
  rw [div_rpow hx0.le hl.le, div_lt_iff₀ (rpow_pos_of_pos hl _)] at h1
  have h2 : 0 < log y - log x := sub_pos.mpr (log_lt_log hx0 hxy)
  rw [← one_add_gapRatio hl hx hxy]
  nlinarith

/-- And climbs after it. -/
lemma hazardRatio_climbs (hl : 0 < l) (hx : l < x) (hxy : x < y) :
    StrictMonoOn (hazardRatio y l x) (Ici (turnShape y l x)) := by
  have hx0 := hl.trans hx
  have ht := turnShape_pos hl hx hxy
  refine hazardRatio_mono (hx0.trans hxy) hl hx (convex_Ici _) (fun b hb => lt_of_lt_of_le ht hb) ?_
  intro b hb
  rw [interior_Ici] at hb
  have h1 : 1 + gapRatio y l x < (x / l) ^ b := by
    rw [← turn_eq hl hx hxy]
    exact rpow_lt_rpow_of_exponent_lt (by rwa [lt_div_iff₀ hl, one_mul]) hb
  rw [div_rpow hx0.le hl.le, lt_div_iff₀ (rpow_pos_of_pos hl _)] at h1
  have h2 : 0 < log y - log x := sub_pos.mpr (log_lt_log hx0 hxy)
  rw [← one_add_gapRatio hl hx hxy]
  nlinarith

/-- For `y ≤ x`, `R` falls all the way. -/
lemma hazardRatio_falls_always (hy : 0 < y) (hl : 0 < l) (hx : l < x) (hyx : y ≤ x) :
    StrictAntiOn (hazardRatio y l x) (Ioi 0) := by
  have hx0 := hl.trans hx
  refine hazardRatio_anti hy hl hx (convex_Ioi _) (fun b hb => hb) ?_
  intro b hb
  rw [interior_Ioi] at hb
  have h1 : log y - log x ≤ 0 := sub_nonpos.mpr (log_le_log hy hyx)
  have h2 : log y - log x < log y - log l := sub_lt_sub_left (log_lt_log hl hx) _
  have h3 : l ^ b < x ^ b := rpow_lt_rpow hl.le hx hb
  have h4 : 0 < l ^ b := rpow_pos_of_pos hl _
  nlinarith

lemma continuousOn_hazardRatio (hy : 0 < y) (hl : 0 < l) (hx : l < x) :
    ContinuousOn (hazardRatio y l x) (Ioi 0) := by
  intro b hb
  have hg := lateGap_pos hl hx hb
  refine ContinuousAt.continuousWithinAt (ContinuousAt.div ?_ ?_ hg.ne')
  · exact continuousAt_const.rpow continuousAt_id (Or.inl hy.ne')
  · exact (continuousAt_const.rpow continuousAt_id (Or.inl (hl.trans hx).ne')).sub
      (continuousAt_const.rpow continuousAt_id (Or.inl hl.ne'))

/-- `R` has no upper limit as the shape goes to 0. -/
lemma hazardRatio_start (hy : 0 < y) (hl : 0 < l) (hx : l < x) :
    Tendsto (hazardRatio y l x) (𝓝[>] 0) atTop := by
  have hc : ∀ {a : ℝ}, 0 < a → Tendsto (fun b : ℝ => a ^ b) (𝓝[>] 0) (𝓝 1) := by
    intro a ha
    have h1 : ContinuousAt (fun b : ℝ => a ^ b) 0 := continuousAt_const.rpow continuousAt_id (Or.inl ha.ne')
    have h2 := h1.tendsto
    rw [rpow_zero] at h2
    exact h2.mono_left nhdsWithin_le_nhds
  have hg : Tendsto (lateGap l x) (𝓝[>] 0) (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
    · have := (hc (hl.trans hx)).sub (hc hl)
      rwa [sub_self] at this
    · filter_upwards [self_mem_nhdsWithin] with b hb using lateGap_pos hl hx hb
  exact (hc hy).pos_mul_atTop one_pos (tendsto_inv_nhdsGT_zero.comp hg)

lemma hazardRatio_eq (hy : 0 < y) (hl : 0 < l) (hx : l < x) (b : ℝ) :
    hazardRatio y l x b = (y / x) ^ b * (1 - (l / x) ^ b)⁻¹ := by
  have hx0 := hl.trans hx
  have h1 : 0 < x ^ b := rpow_pos_of_pos hx0 _
  unfold hazardRatio lateGap
  rw [div_rpow hy.le hx0.le, div_rpow hl.le hx0.le]
  have h2 : 1 - l ^ b / x ^ b = (x ^ b - l ^ b) / x ^ b := by field_simp
  rw [h2, inv_div]
  field_simp

lemma tendsto_late (hl : 0 < l) (hx : l < x) :
    Tendsto (fun b : ℝ => (1 - (l / x) ^ b)⁻¹) atTop (𝓝 1) := by
  have hx0 := hl.trans hx
  have h1 : Tendsto (fun b : ℝ => (l / x) ^ b) atTop (𝓝 0) :=
    tendsto_rpow_atTop_of_base_lt_one _ (by linarith [div_pos hl hx0]) (by rwa [div_lt_one hx0])
  have h2 := (h1.const_sub 1).inv₀ (by norm_num)
  simpa using h2

/-- For `x < y`, `R` has no upper limit as the shape grows. -/
lemma hazardRatio_end (hl : 0 < l) (hx : l < x) (hxy : x < y) :
    Tendsto (hazardRatio y l x) atTop atTop := by
  have hx0 := hl.trans hx
  have hy := hx0.trans hxy
  have h1 : Tendsto (fun b : ℝ => (y / x) ^ b) atTop atTop :=
    tendsto_rpow_atTop_of_base_gt_one _ (by rwa [lt_div_iff₀ hx0, one_mul])
  refine (h1.atTop_mul_pos one_pos (tendsto_late hl hx)).congr fun b => ?_
  rw [hazardRatio_eq hy hl hx]

/-- For `y < x` it goes to 0. -/
lemma hazardRatio_end_zero (hy : 0 < y) (hl : 0 < l) (hx : l < x) (hyx : y < x) :
    Tendsto (hazardRatio y l x) atTop (𝓝 0) := by
  have hx0 := hl.trans hx
  have h1 : Tendsto (fun b : ℝ => (y / x) ^ b) atTop (𝓝 0) :=
    tendsto_rpow_atTop_of_base_lt_one _ (by linarith [div_pos hy hx0]) (by rwa [div_lt_one hx0])
  have h2 := h1.mul (tendsto_late hl hx)
  rw [zero_mul] at h2
  exact h2.congr fun b => (hazardRatio_eq hy hl hx b).symm

/-- For `y = x` it goes to 1, and is always above it. -/
lemma hazardRatio_end_one (hl : 0 < l) (hx : l < x) :
    Tendsto (hazardRatio x l x) atTop (𝓝 1) := by
  have hx0 := hl.trans hx
  refine (tendsto_late hl hx).congr fun b => ?_
  rw [hazardRatio_eq hx0 hl hx, div_self hx0.ne', one_rpow, one_mul]

lemma one_lt_hazardRatio (hl : 0 < l) (hx : l < x) {b : ℝ} (hb : 0 < b) : 1 < hazardRatio x l x b := by
  unfold hazardRatio
  rw [lt_div_iff₀ (lateGap_pos hl hx hb)]
  unfold lateGap
  linarith [rpow_pos_of_pos hl b]

/-! ## From the ratio to the peaks -/

/-- No peak where the curve is no lower all the way to some shape beside it. -/
lemma IsPeakOf.not_beside {g : ℝ → ℝ} {b d : ℝ} (h : IsPeakOf g (Ioi 0) b) (hd : 0 < d) (hne : b ≠ d)
    (H : ∀ c, c ∈ Ioo (min b d) (max b d) → g b ≤ g c) : False := by
  obtain ⟨hb, hev⟩ := h
  rcases lt_or_gt_of_ne hne with h1 | h1
  · rw [min_eq_left h1.le, max_eq_right h1.le] at H
    have h2 : ∀ᶠ c in 𝓝[>] b, c ∈ Ioo b d := Ioo_mem_nhdsGT h1
    obtain ⟨c, hc, hcl⟩ := (h2.and (hev.filter_mono nhdsWithin_le_nhds)).exists
    exact absurd (hcl (mem_Ioi.mpr (lt_trans hb hc.1)) hc.1.ne') (not_lt.mpr (H c hc))
  · rw [min_eq_right h1.le, max_eq_left h1.le] at H
    have h2 : ∀ᶠ c in 𝓝[<] b, c ∈ Ioo d b := Ioo_mem_nhdsLT h1
    obtain ⟨c, hc, hcl⟩ := (h2.and (hev.filter_mono nhdsWithin_le_nhds)).exists
    exact absurd (hcl (mem_Ioi.mpr (lt_trans hd hc.1)) hc.2.ne) (not_lt.mpr (H c hc))

/-- The Weibull `(alpha, beta)` gives both groups exactly the share still working that was seen. -/
def GivesShares (y l x f s f' s' alpha beta : ℝ) : Prop :=
  surv alpha beta y = s / (f + s) ∧ surv alpha beta x / surv alpha beta l = s' / (f' + s')

/-- The best scale at a shape whose ratio is `k`. -/
noncomputable def matchScale (l x f' s' b : ℝ) : ℝ := scaleAt b (groupTop f' s' / lateGap l x b)

/-- Where `R = k` the Weibull with that scale gives both shares, and no Weibull is higher. -/
lemma matched (hy : 0 < y) (hl : 0 < l) (hx : l < x) (hf : 0 < f) (hs : 0 < s) (hf' : 0 < f')
    (hs' : 0 < s') {b : ℝ} (hb : 0 < b) (hk : hazardRatio y l x b = shareRatio f s f' s') :
    GivesShares y l x f s f' s' (matchScale l x f' s' b) b ∧
      logLik (twoGroups y l x f s f' s') (matchScale l x f' s' b) b =
        groupLik f s (groupTop f s) + groupLik f' s' (groupTop f' s') ∧
      IsBest (twoGroups y l x f s f' s') (matchScale l x f' s' b) b := by
  have hx0 := hl.trans hx
  have hcF := groupTop_pos hf hs
  have hcG := groupTop_pos hf' hs'
  have hg := lateGap_pos hl hx hb
  have hlam : 0 < groupTop f' s' / lateGap l x b := by positivity
  have eB : lateGap l x b * (groupTop f' s' / lateGap l x b) = groupTop f' s' :=
    mul_div_cancel₀ _ hg.ne'
  have eA : y ^ b * (groupTop f' s' / lateGap l x b) = groupTop f s := by
    have : hazardRatio y l x b * groupTop f' s' = groupTop f s := by
      rw [hk, shareRatio, div_mul_cancel₀ _ hcG.ne']
    rw [← this, hazardRatio]; ring
  have e := rateLik_twoGroups (f := f) (s := s) (f' := f') (s' := s') hy hl hx hb hlam
  rw [eA, eB] at e
  refine ⟨⟨?_, ?_⟩, e, scaleAt_pos hlam, hb, fun a c ha hc => ?_⟩
  · rw [matchScale, surv_scaleAt hb hlam hy.le, eA, exp_neg, exp_groupTop hf hs, inv_div]
  · rw [matchScale, surv_scaleAt hb hlam hx0.le, surv_scaleAt hb hlam hl.le, ← exp_sub,
      show -(x ^ b * (groupTop f' s' / lateGap l x b)) - -(l ^ b * (groupTop f' s' / lateGap l x b)) =
        -(lateGap l x b * (groupTop f' s' / lateGap l x b)) by unfold lateGap; ring,
      eB, exp_neg, exp_groupTop hf' hs', inv_div]
  · have hr : 0 < a ^ (-c) := rpow_pos_of_pos ha _
    have e2 := rateLik_twoGroups (f := f) (s := s) (f' := f') (s' := s') hy hl hx hc hr
    unfold rateLik at e2
    rw [scaleAt_rate ha hc] at e2
    rw [e2, matchScale]
    unfold rateLik at e
    rw [e]
    exact add_le_add ((hill_groupLik hf hs).le hcF (mul_pos (rpow_pos_of_pos hy _) hr))
      ((hill_groupLik hf' hs').le hcG (mul_pos (lateGap_pos hl hx hc) hr))

/-- The peaks, by their shapes. -/
lemma twoGroups_peak_iff (hy : 0 < y) (hl : 0 < l) (hx : l < x) (hf : 0 < f) (hs : 0 < s)
    (hf' : 0 < f') (hs' : 0 < s') {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    IsPeak (twoGroups y l x f s f' s') a b ↔
      (∀ a', 0 < a' → logLik (twoGroups y l x f s f' s') a' b ≤ logLik (twoGroups y l x f s f' s') a b) ∧
        IsPeakOf (bestLik (twoGroups y l x f s f' s')) (Ioi 0) b := by
  rw [isPeak_iff_curve (twoGroups_legal hy hl hx hf hs hf' hs') (twoGroups_says hy) ha hb,
    twoGroups_bestShapes hy hl hx hf hs hf' hs']

/-- If the curve has a peak at just the shape `b`, the likelihood has just one peak, with that shape. -/
lemma twoGroups_one (hy : 0 < y) (hl : 0 < l) (hx : l < x) (hf : 0 < f) (hs : 0 < s)
    (hf' : 0 < f') (hs' : 0 < s') {b : ℝ} (hb : 0 < b)
    (htop : ∀ c, 0 < c → c ≠ b →
      bestLik (twoGroups y l x f s f' s') c < bestLik (twoGroups y l x f s f' s') b)
    (hno : ∀ c, 0 < c → c ≠ b → ¬ IsPeakOf (bestLik (twoGroups y l x f s f' s')) (Ioi 0) c) :
    ∃ a, {p : ℝ × ℝ | IsPeak (twoGroups y l x f s f' s') p.1 p.2} = {(a, b)} ∧
      {p : ℝ × ℝ | IsBest (twoGroups y l x f s f' s') p.1 p.2} = {(a, b)} := by
  have hL := twoGroups_legal (f := f) (s := s) (f' := f') (s' := s') hy hl hx hf hs hf' hs'
  have hS := twoGroups_says (l := l) (x := x) (f := f) (s := s) (f' := f') (s' := s') hy
  obtain ⟨a, ha, hmax⟩ := twoGroups_best (f := f) (s := s) (f' := f') (s' := s') hy hl hx hf hs hf' hs' hb
  have hp : IsPeak (twoGroups y l x f s f' s') a b := by
    refine (twoGroups_peak_iff hy hl hx hf hs hf' hs' ha hb).mpr ⟨hmax, hb, ?_⟩
    exact Eventually.of_forall fun c hc hne => htop c hc hne
  have hbest : IsBest (twoGroups y l x f s f' s') a b := by
    refine ⟨ha, hb, fun a' b' ha' hb' => ?_⟩
    obtain ⟨a'', ha'', hmax''⟩ :=
      twoGroups_best (f := f) (s := s) (f' := f') (s' := s') hy hl hx hf hs hf' hs' hb'
    refine (hmax'' a' ha').trans ?_
    rw [← bestLik_eq ha'' hmax'', ← bestLik_eq ha hmax]
    rcases eq_or_ne b' b with rfl | hne
    · exact le_rfl
    · exact (htop b' hb' hne).le
  refine ⟨a, ?_, ?_⟩
  · ext ⟨a', b'⟩
    simp only [mem_ofPred_eq, mem_singleton_iff]
    constructor
    · intro hp'
      have hb' : b' = b := by
        by_contra hne
        exact hno b' hp'.2.1 hne ((twoGroups_peak_iff hy hl hx hf hs hf' hs' hp'.1 hp'.2.1).mp hp').2
      exact (peaks_of_curve hL hS).injOn hp' hp hb'
    · intro h
      rw [Prod.mk.injEq] at h
      rw [h.1, h.2]; exact hp
  · ext ⟨a', b'⟩
    simp only [mem_ofPred_eq, mem_singleton_iff]
    constructor
    · rintro ⟨ha', hb', hmax'⟩
      have hown : ∀ c, 0 < c → logLik (twoGroups y l x f s f' s') c b' ≤
          logLik (twoGroups y l x f s f' s') a' b' := fun c hc => hmax' c b' hc hb'
      have hb2 : b' = b := by
        by_contra hne
        have h := htop b' hb' hne
        rw [bestLik_eq ha' hown, bestLik_eq ha hmax] at h
        exact absurd (hmax' a b ha hb) (not_le.mpr h)
      subst hb2
      have hp' : IsPeak (twoGroups y l x f s f' s') a' b' :=
        (twoGroups_peak_iff hy hl hx hf hs hf' hs' ha' hb).mpr
          ⟨hown, hb, Eventually.of_forall fun c hc hne => htop c hc hne⟩
      exact (peaks_of_curve hL hS).injOn hp' hp rfl
    · intro h
      rw [Prod.mk.injEq] at h
      rw [h.1, h.2]; exact hbest

/-! ## Theorem 1 -/

/-- **Theorem 1, two equal peaks.** Let group A be looked at later than group B (`x < y`), and let
`k > K`. Then there are exactly two peaks. Both give each group exactly the share seen, so they are equally
high, and no Weibull is higher. -/
theorem two_equal_peaks (hl : 0 < l) (hx : l < x) (hxy : x < y) (hf : 0 < f) (hs : 0 < s)
    (hf' : 0 < f') (hs' : 0 < s') (hk : leastRatio y l x < shareRatio f s f' s') :
    ∃ a₁ b₁ a₂ b₂, b₁ < turnShape y l x ∧ turnShape y l x < b₂ ∧
      {p : ℝ × ℝ | IsPeak (twoGroups y l x f s f' s') p.1 p.2} = {(a₁, b₁), (a₂, b₂)} ∧
      logLik (twoGroups y l x f s f' s') a₁ b₁ = logLik (twoGroups y l x f s f' s') a₂ b₂ ∧
      IsBest (twoGroups y l x f s f' s') a₁ b₁ ∧ IsBest (twoGroups y l x f s f' s') a₂ b₂ ∧
      GivesShares y l x f s f' s' a₁ b₁ ∧ GivesShares y l x f s f' s' a₂ b₂ := by
  have hx0 := hl.trans hx
  have hy := hx0.trans hxy
  have ht := turnShape_pos hl hx hxy
  have hL := twoGroups_legal (f := f) (s := s) (f' := f') (s' := s') hy hl hx hf hs hf' hs'
  have hS := twoGroups_says (l := l) (x := x) (f := f) (s := s) (f' := f') (s' := s') hy
  have hfall := hazardRatio_falls hl hx hxy
  have hclimb := hazardRatio_climbs hl hx hxy
  have hcont := continuousOn_hazardRatio hy hl hx
  have hturn := hazardRatio_turn hl hx hxy
  have near := fun {b c : ℝ} (hb : 0 < b) (hc : 0 < c) =>
    twoGroups_nearer (f := f) (s := s) (f' := f') (s' := s') hy hl hx hf hs hf' hs' hb hc
  set t := turnShape y l x with htdef
  set k := shareRatio f s f' s' with hkdef
  set R := hazardRatio y l x with hR
  rw [← hturn] at hk
  -- the two shapes at which `R` is `k`
  obtain ⟨b₁, h1, e1⟩ : ∃ b ∈ Ioo 0 t, R b = k := by
    obtain ⟨d, hd, hdk⟩ := ((show ∀ᶠ c in 𝓝[>] (0:ℝ), c ∈ Ioo 0 t from Ioo_mem_nhdsGT ht).and
      ((hazardRatio_start hy hl hx).eventually_gt_atTop k)).exists
    obtain ⟨b, hb, e⟩ := intermediate_value_Ioo' hd.2.le
      (hcont.mono fun z hz => lt_of_lt_of_le hd.1 hz.1) ⟨hk, hdk⟩
    exact ⟨b, ⟨hd.1.trans hb.1, hb.2⟩, e⟩
  obtain ⟨b₂, h2, e2⟩ : ∃ b, t < b ∧ R b = k := by
    obtain ⟨d, hd, hdk⟩ := ((eventually_gt_atTop t).and
      ((hazardRatio_end hl hx hxy).eventually_gt_atTop k)).exists
    obtain ⟨b, hb, e⟩ := intermediate_value_Ioo (le_of_lt hd)
      (hcont.mono fun z hz => lt_of_lt_of_le ht hz.1) ⟨hk, hdk⟩
    exact ⟨b, hb.1, e⟩
  have p1 : 0 < b₁ := h1.1
  have p2 : 0 < b₂ := ht.trans h2
  have m1 := matched hy hl hx hf hs hf' hs' p1 e1
  have m2 := matched hy hl hx hf hs hf' hs' p2 e2
  -- where `R` is `k` the curve is higher than anywhere else
  have high : ∀ {b c : ℝ}, 0 < b → 0 < c → R b = k → R c ≠ k →
      bestLik (twoGroups y l x f s f' s') c < bestLik (twoGroups y l x f s f' s') b := by
    intro b c hb hc hbk hck
    rcases lt_or_gt_of_ne hck with h | h
    · exact near hc hb (Or.inl ⟨by rwa [hbk], hbk.le⟩)
    · exact near hc hb (Or.inr ⟨by rwa [hbk], hbk.ge⟩)
  have peak1 : IsPeakOf (bestLik (twoGroups y l x f s f' s')) (Ioi 0) b₁ := by
    refine ⟨p1, ?_⟩
    filter_upwards [Ioo_mem_nhds p1 h1.2] with c hc hc0 hne
    refine high p1 hc0 e1 fun h => hne (hfall.injOn ⟨hc.1, hc.2.le⟩ ⟨p1, h1.2.le⟩ (h.trans e1.symm))
  have peak2 : IsPeakOf (bestLik (twoGroups y l x f s f' s')) (Ioi 0) b₂ := by
    refine ⟨p2, ?_⟩
    filter_upwards [Ioi_mem_nhds h2] with c hc hc0 hne
    refine high p2 hc0 e2 fun h => hne (hclimb.injOn (mem_Ici.mpr (le_of_lt hc)) (mem_Ici.mpr h2.le)
      (h.trans e2.symm))
  have only : ∀ b, 0 < b → IsPeakOf (bestLik (twoGroups y l x f s f' s')) (Ioi 0) b → b = b₁ ∨ b = b₂ := by
    intro b hb hp
    by_contra hcon
    push Not at hcon
    rcases le_or_gt b t with hbt | hbt
    · refine hp.not_beside p1 hcon.1 fun c hc => ?_
      rcases lt_or_gt_of_ne hcon.1 with h | h
      · rw [min_eq_left h.le, max_eq_right h.le] at hc
        have hct : c < t := hc.2.trans h1.2
        refine (near hb (hb.trans hc.1) (Or.inr ⟨?_, ?_⟩)).le
        · exact hfall ⟨hb, hbt⟩ ⟨hb.trans hc.1, hct.le⟩ hc.1
        · exact e1 ▸ (hfall ⟨hb.trans hc.1, hct.le⟩ ⟨p1, h1.2.le⟩ hc.2).le
      · rw [min_eq_right h.le, max_eq_left h.le] at hc
        have hct : c < t := hc.2.trans_le hbt
        refine (near hb (p1.trans hc.1) (Or.inl ⟨?_, ?_⟩)).le
        · exact hfall ⟨p1.trans hc.1, hct.le⟩ ⟨hb, hbt⟩ hc.2
        · exact e1 ▸ (hfall ⟨p1, h1.2.le⟩ ⟨p1.trans hc.1, hct.le⟩ hc.1).le
    · refine hp.not_beside p2 hcon.2 fun c hc => ?_
      rcases lt_or_gt_of_ne hcon.2 with h | h
      · rw [min_eq_left h.le, max_eq_right h.le] at hc
        have hct : t < c := hbt.trans hc.1
        refine (near hb (hb.trans hc.1) (Or.inl ⟨?_, ?_⟩)).le
        · exact hclimb (mem_Ici.mpr hbt.le) (mem_Ici.mpr hct.le) hc.1
        · exact e2 ▸ (hclimb (mem_Ici.mpr hct.le) (mem_Ici.mpr h2.le) hc.2).le
      · rw [min_eq_right h.le, max_eq_left h.le] at hc
        have hct : t < c := h2.trans hc.1
        refine (near hb (p2.trans hc.1) (Or.inr ⟨?_, ?_⟩)).le
        · exact hclimb (mem_Ici.mpr hct.le) (mem_Ici.mpr hbt.le) hc.2
        · exact e2 ▸ (hclimb (mem_Ici.mpr h2.le) (mem_Ici.mpr hct.le) hc.1).le
  have P1 := (twoGroups_peak_iff hy hl hx hf hs hf' hs' m1.2.2.1 p1).mpr
    ⟨fun a ha => m1.2.2.2.2 a b₁ ha p1, peak1⟩
  have P2 := (twoGroups_peak_iff hy hl hx hf hs hf' hs' m2.2.2.1 p2).mpr
    ⟨fun a ha => m2.2.2.2.2 a b₂ ha p2, peak2⟩
  refine ⟨matchScale l x f' s' b₁, b₁, matchScale l x f' s' b₂, b₂, h1.2, h2, ?_,
    m1.2.1.trans m2.2.1.symm, m1.2.2, m2.2.2, m1.1, m2.1⟩
  ext ⟨a, b⟩
  simp only [mem_ofPred_eq, mem_insert_iff, mem_singleton_iff]
  constructor
  · intro hp
    rcases only b hp.2.1 ((twoGroups_peak_iff hy hl hx hf hs hf' hs' hp.1 hp.2.1).mp hp).2 with h | h
    · exact Or.inl ((peaks_of_curve hL hS).injOn hp P1 h)
    · exact Or.inr ((peaks_of_curve hL hS).injOn hp P2 h)
  · rintro (h | h) <;> rw [Prod.mk.injEq] at h <;> rw [h.1, h.2]
    · exact P1
    · exact P2

/-- **Theorem 1, one peak.** With `x < y` and `k ≤ K` there is exactly one peak. It is the one best answer, and
its shape, `log (1 + r) / log (x / l)`, depends on the three ages alone. -/
theorem one_peak_at_turn (hl : 0 < l) (hx : l < x) (hxy : x < y) (hf : 0 < f) (hs : 0 < s)
    (hf' : 0 < f') (hs' : 0 < s') (hk : shareRatio f s f' s' ≤ leastRatio y l x) :
    ∃ a, {p : ℝ × ℝ | IsPeak (twoGroups y l x f s f' s') p.1 p.2} = {(a, turnShape y l x)} ∧
      {p : ℝ × ℝ | IsBest (twoGroups y l x f s f' s') p.1 p.2} = {(a, turnShape y l x)} := by
  have hy := (hl.trans hx).trans hxy
  have ht := turnShape_pos hl hx hxy
  have hfall := hazardRatio_falls hl hx hxy
  have hclimb := hazardRatio_climbs hl hx hxy
  rw [← hazardRatio_turn hl hx hxy] at hk
  have near := fun {b c : ℝ} (hb : 0 < b) (hc : 0 < c) =>
    twoGroups_nearer (f := f) (s := s) (f' := f') (s' := s') hy hl hx hf hs hf' hs' hb hc
  have low : ∀ c, 0 < c → c ≠ turnShape y l x →
      hazardRatio y l x (turnShape y l x) < hazardRatio y l x c := by
    intro c hc hne
    rcases lt_or_gt_of_ne hne with h | h
    · exact hfall ⟨hc, h.le⟩ ⟨ht, le_rfl⟩ h
    · exact hclimb (mem_Ici.mpr le_rfl) (mem_Ici.mpr h.le) h
  refine twoGroups_one hy hl hx hf hs hf' hs' ht (fun c hc hne => near hc ht (Or.inr ⟨low c hc hne, hk⟩)) ?_
  intro b hb hne hp
  refine hp.not_beside ht hne fun c hc => ?_
  have hc0 : 0 < c := (lt_min hb ht).trans hc.1
  have hkc : shareRatio f s f' s' ≤ hazardRatio y l x c := by
    rcases eq_or_ne c (turnShape y l x) with h | h
    · rw [h]; exact hk
    · exact hk.trans (low c hc0 h).le
  refine (near hb hc0 (Or.inr ⟨?_, hkc⟩)).le
  rcases lt_or_gt_of_ne hne with h | h
  · rw [min_eq_left h.le, max_eq_right h.le] at hc
    exact hfall ⟨hb, h.le⟩ ⟨hc0, hc.2.le⟩ hc.1
  · rw [min_eq_right h.le, max_eq_left h.le] at hc
    exact hclimb (mem_Ici.mpr hc.1.le) (mem_Ici.mpr h.le) hc.2

/-- One peak where `R` falls all the way and passes `k`. -/
lemma one_peak_of_pass (hy : 0 < y) (hl : 0 < l) (hx : l < x) (hyx : y ≤ x) (hf : 0 < f) (hs : 0 < s)
    (hf' : 0 < f') (hs' : 0 < s') (hd : ∃ d, 0 < d ∧ hazardRatio y l x d < shareRatio f s f' s') :
    ∃ a b, {p : ℝ × ℝ | IsPeak (twoGroups y l x f s f' s') p.1 p.2} = {(a, b)} ∧
      {p : ℝ × ℝ | IsBest (twoGroups y l x f s f' s') p.1 p.2} = {(a, b)} ∧
      GivesShares y l x f s f' s' a b := by
  have hfall := hazardRatio_falls_always hy hl hx hyx
  have hcont := continuousOn_hazardRatio hy hl hx
  have near := fun {b c : ℝ} (hb : 0 < b) (hc : 0 < c) =>
    twoGroups_nearer (f := f) (s := s) (f' := f') (s' := s') hy hl hx hf hs hf' hs' hb hc
  obtain ⟨d, hd, hdk⟩ := hd
  obtain ⟨b, hb, e⟩ : ∃ b, 0 < b ∧ hazardRatio y l x b = shareRatio f s f' s' := by
    obtain ⟨d', hd', hdk'⟩ := ((show ∀ᶠ c in 𝓝[>] (0:ℝ), c ∈ Ioo 0 d from Ioo_mem_nhdsGT hd).and
      ((hazardRatio_start hy hl hx).eventually_gt_atTop (shareRatio f s f' s'))).exists
    obtain ⟨b, hb, e⟩ := intermediate_value_Ioo' hd'.2.le
      (hcont.mono fun z hz => lt_of_lt_of_le hd'.1 hz.1) ⟨hdk, hdk'⟩
    exact ⟨b, hd'.1.trans hb.1, e⟩
  have htop : ∀ c, 0 < c → c ≠ b → bestLik (twoGroups y l x f s f' s') c < bestLik (twoGroups y l x f s f' s') b := by
    intro c hc hne
    rcases lt_or_gt_of_ne hne with h | h
    · exact near hc hb (Or.inr ⟨hfall hc hb h, e.ge⟩)
    · exact near hc hb (Or.inl ⟨hfall hb hc h, e.le⟩)
  have hno : ∀ c, 0 < c → c ≠ b → ¬ IsPeakOf (bestLik (twoGroups y l x f s f' s')) (Ioi 0) c := by
    intro c hc hne hp
    refine hp.not_beside hb hne fun v hv => ?_
    have hv0 : 0 < v := (lt_min hc hb).trans hv.1
    rcases lt_or_gt_of_ne hne with h | h
    · rw [min_eq_left h.le, max_eq_right h.le] at hv
      exact (near hc hv0 (Or.inr ⟨hfall hc hv0 hv.1, e ▸ (hfall hv0 hb hv.2).le⟩)).le
    · rw [min_eq_right h.le, max_eq_left h.le] at hv
      exact (near hc hv0 (Or.inl ⟨hfall hv0 hc hv.2, e ▸ (hfall hb hv0 hv.1).le⟩)).le
  obtain ⟨a, hp, hbest⟩ := twoGroups_one hy hl hx hf hs hf' hs' hb htop hno
  refine ⟨a, b, hp, hbest, ?_⟩
  have m := matched hy hl hx hf hs hf' hs' hb e
  have hpm : IsPeak (twoGroups y l x f s f' s') (matchScale l x f' s' b) b := by
    have hpa : IsPeak (twoGroups y l x f s f' s') a b := by
      have : (a, b) ∈ {p : ℝ × ℝ | IsPeak (twoGroups y l x f s f' s') p.1 p.2} := by rw [hp]; rfl
      exact this
    exact (twoGroups_peak_iff hy hl hx hf hs hf' hs' m.2.2.1 hb).mpr
      ⟨fun a' ha' => m.2.2.2.2 a' b ha' hb,
        ((twoGroups_peak_iff hy hl hx hf hs hf' hs' hpa.1 hb).mp hpa).2⟩
  have hm : (matchScale l x f' s' b, b) ∈ {p : ℝ × ℝ | IsPeak (twoGroups y l x f s f' s') p.1 p.2} := hpm
  rw [hp, mem_singleton_iff, Prod.mk.injEq] at hm
  rw [← hm.1]; exact m.1

/-- **Theorem 1, group A looked at sooner.** For `y < x` there is exactly one peak. It is the one best
answer and gives both shares exactly. -/
theorem one_peak_sooner (hy : 0 < y) (hl : 0 < l) (hx : l < x) (hyx : y < x) (hf : 0 < f) (hs : 0 < s)
    (hf' : 0 < f') (hs' : 0 < s') :
    ∃ a b, {p : ℝ × ℝ | IsPeak (twoGroups y l x f s f' s') p.1 p.2} = {(a, b)} ∧
      {p : ℝ × ℝ | IsBest (twoGroups y l x f s f' s') p.1 p.2} = {(a, b)} ∧
      GivesShares y l x f s f' s' a b := by
  refine one_peak_of_pass hy hl hx hyx.le hf hs hf' hs' ?_
  obtain ⟨d, hd, hdk⟩ := ((eventually_gt_atTop (0 : ℝ)).and
    ((hazardRatio_end_zero hy hl hx hyx).eventually_lt_const (shareRatio_pos hf hs hf' hs'))).exists
  exact ⟨d, hd, hdk⟩

/-- **Theorem 1, both looked at at one age.** For `y = x` there is exactly one peak if `k > 1`, and
it is the one best answer. -/
theorem one_peak_same_age (hl : 0 < l) (hx : l < x) (hf : 0 < f) (hs : 0 < s)
    (hf' : 0 < f') (hs' : 0 < s') (hk : 1 < shareRatio f s f' s') :
    ∃ a b, {p : ℝ × ℝ | IsPeak (twoGroups x l x f s f' s') p.1 p.2} = {(a, b)} ∧
      {p : ℝ × ℝ | IsBest (twoGroups x l x f s f' s') p.1 p.2} = {(a, b)} ∧
      GivesShares x l x f s f' s' a b := by
  refine one_peak_of_pass (hl.trans hx) hl hx le_rfl hf hs hf' hs' ?_
  obtain ⟨d, hd, hdk⟩ := ((eventually_gt_atTop (0 : ℝ)).and
    ((hazardRatio_end_one hl hx).eventually_lt_const hk)).exists
  exact ⟨d, hd, hdk⟩

/-- **And no best answer, nor a peak, if `k ≤ 1`.** -/
theorem no_best_same_age (hl : 0 < l) (hx : l < x) (hf : 0 < f) (hs : 0 < s)
    (hf' : 0 < f') (hs' : 0 < s') (hk : shareRatio f s f' s' ≤ 1) :
    (∀ a b, ¬ IsPeak (twoGroups x l x f s f' s') a b) ∧
      ∀ a b, ¬ IsBest (twoGroups x l x f s f' s') a b := by
  have hx0 := hl.trans hx
  have hfall := hazardRatio_falls_always hx0 hl hx le_rfl
  have climb : ∀ {b c : ℝ}, 0 < b → b < c → bestLik (twoGroups x l x f s f' s') b <
      bestLik (twoGroups x l x f s f' s') c := fun hb hbc =>
    twoGroups_nearer hx0 hl hx hf hs hf' hs' hb (hb.trans hbc) (Or.inr ⟨hfall hb (hb.trans hbc) hbc,
      hk.trans (one_lt_hazardRatio hl hx (hb.trans hbc)).le⟩)
  constructor
  · intro a b hp
    have hb := hp.2.1
    refine ((twoGroups_peak_iff hx0 hl hx hf hs hf' hs' hp.1 hb).mp hp).2.not_beside
      (d := b + 1) (by linarith) (by linarith) fun c hc => ?_
    rw [min_eq_left (by linarith)] at hc
    exact (climb hb hc.1).le
  · rintro a b ⟨ha, hb, hmax⟩
    obtain ⟨a', ha', hmax'⟩ := twoGroups_best (f := f) (s := s) (f' := f') (s' := s') hx0 hl hx hf hs hf' hs'
      (show 0 < b + 1 by linarith)
    have h1 := climb hb (show b < b + 1 by linarith)
    rw [bestLik_eq ha fun c hc => hmax c b hc hb, bestLik_eq ha' hmax'] at h1
    exact absurd (hmax a' (b + 1) ha' (by linarith)) (not_le.mpr h1)

/-- **Theorem 1 in one line.** There are two peaks if and only if group A was looked at later than group B
and `k > K`; else there is one, or none. -/
theorem two_peaks_iff (hy : 0 < y) (hl : 0 < l) (hx : l < x) (hf : 0 < f) (hs : 0 < s)
    (hf' : 0 < f') (hs' : 0 < s') :
    ({p : ℝ × ℝ | IsPeak (twoGroups y l x f s f' s') p.1 p.2}.encard = 2 ↔
      x < y ∧ leastRatio y l x < shareRatio f s f' s') ∧
    {p : ℝ × ℝ | IsPeak (twoGroups y l x f s f' s') p.1 p.2}.encard ≤ 2 := by
  have two : x < y ∧ leastRatio y l x < shareRatio f s f' s' →
      {p : ℝ × ℝ | IsPeak (twoGroups y l x f s f' s') p.1 p.2}.encard = 2 := by
    rintro ⟨h1, h2⟩
    obtain ⟨a₁, b₁, a₂, b₂, h3, h4, h5, -⟩ := two_equal_peaks hl hx h1 hf hs hf' hs' h2
    rw [h5]
    refine encard_pair fun h => ?_
    rw [Prod.mk.injEq] at h
    linarith [h.2]
  have one : ¬(x < y ∧ leastRatio y l x < shareRatio f s f' s') →
      {p : ℝ × ℝ | IsPeak (twoGroups y l x f s f' s') p.1 p.2}.encard ≤ 1 := by
    intro h
    rcases lt_trichotomy y x with h1 | h1 | h1
    · obtain ⟨a, b, h2, -⟩ := one_peak_sooner hy hl hx h1 hf hs hf' hs'
      rw [h2, encard_singleton]
    · subst h1
      rcases lt_or_ge 1 (shareRatio f s f' s') with h2 | h2
      · obtain ⟨a, b, h3, -⟩ := one_peak_same_age hl hx hf hs hf' hs' h2
        rw [h3, encard_singleton]
      · have h3 := (no_best_same_age hl hx hf hs hf' hs' h2).1
        have h4 : {p : ℝ × ℝ | IsPeak (twoGroups y l y f s f' s') p.1 p.2} = ∅ :=
          eq_empty_iff_forall_notMem.mpr fun p hp => h3 p.1 p.2 hp
        rw [h4, encard_empty]; exact bot_le
    · obtain ⟨a, h2, -⟩ := one_peak_at_turn hl hx h1 hf hs hf' hs' (not_lt.mp fun h2 => h ⟨h1, h2⟩)
      rw [h2, encard_singleton]
  constructor
  · refine ⟨fun h => ?_, two⟩
    by_contra hcon
    have := one hcon
    rw [h] at this
    exact absurd this (by decide)
  · by_cases h : x < y ∧ leastRatio y l x < shareRatio f s f' s'
    · exact (two h).le
    · exact (one h).trans (by decide)

/-- **The example.** Of 32 units watched from new, 31 had failed by the age 4. Of 20 that were working at
the age 1, 10 had failed by 2. There are exactly two peaks, equally high, and no Weibull is higher. -/
theorem the_example :
    ∃ a₁ b₁ a₂ b₂, b₁ < b₂ ∧
      {p : ℝ × ℝ | IsPeak (twoGroups 4 1 2 31 1 10 10) p.1 p.2} = {(a₁, b₁), (a₂, b₂)} ∧
      logLik (twoGroups 4 1 2 31 1 10 10) a₁ b₁ = logLik (twoGroups 4 1 2 31 1 10 10) a₂ b₂ ∧
      IsBest (twoGroups 4 1 2 31 1 10 10) a₁ b₁ ∧ IsBest (twoGroups 4 1 2 31 1 10 10) a₂ b₂ := by
  have h2 : 0 < log 2 := log_pos (by norm_num)
  have hr : gapRatio 4 1 2 = 1 := by
    unfold gapRatio
    rw [show (2 : ℝ) / 1 = 2 by norm_num, show (4 : ℝ) / 2 = 2 by norm_num, div_self h2.ne']
  have hK : leastRatio 4 1 2 = 4 := by
    unfold leastRatio
    rw [hr, show (1 : ℝ) + 1 / 1 = (2 : ℕ) by norm_num, rpow_natCast]
    norm_num
  have hk : shareRatio 31 1 10 10 = 5 := by
    unfold shareRatio groupTop
    rw [show ((31 : ℝ) + 1) / 1 = 2 ^ (5 : ℕ) by norm_num, show ((10 : ℝ) + 10) / 10 = 2 by norm_num,
      log_pow]
    field_simp
    norm_num
  obtain ⟨a₁, b₁, a₂, b₂, h3, h4, h5, h6, h7, h8, -⟩ := two_equal_peaks (y := 4) (l := 1) (x := 2)
    (f := 31) (s := 1) (f' := 10) (s' := 10) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by rw [hK, hk]; norm_num)
  exact ⟨a₁, b₁, a₂, b₂, h3.trans h4, h5, h6, h7, h8⟩

end Groups

end Surpyval

#print axioms Surpyval.two_equal_peaks
#print axioms Surpyval.one_peak_at_turn
#print axioms Surpyval.one_peak_sooner
#print axioms Surpyval.one_peak_same_age
#print axioms Surpyval.no_best_same_age
#print axioms Surpyval.two_peaks_iff
#print axioms Surpyval.the_example
