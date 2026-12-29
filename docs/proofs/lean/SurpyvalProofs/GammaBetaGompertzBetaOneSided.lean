import SurpyvalProofs.GammaBetaGompertzGammaOneSided
import SurpyvalProofs.GammaBetaGompertzBetaBest
import SurpyvalProofs.GeneralLogConcave

/-!
# When there is a best Beta on one-sided rows

Theorem 2 (ii) of `docs/proofs/gamma_beta_gompertz.rst` for the Beta: every row says only on which side of an age between 0 and 1 its unit failed, and no age explains them all. There is a best Beta exactly when the units found failed have a higher mean `log(x / (1 - x))` than those still running.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzBetaOneSided

open GammaDirectLaw GammaBetaGompertzSharper GammaBetaGompertzOneAge GammaBetaGompertzBetaLaw GammaBetaGompertzBetaOneAge GammaBetaGompertzBetaBest GammaBetaGompertzOneSided GeneralLogConcave LimitedShareOwn LimitedShareFamilies LimitedShareFamiliesMore LimitedShareGather LimitedShareGammaBeta

variable {a b t x : ℝ} {rows : List Row}

/-- The page's `y = log(x / (1 - x))`. -/
noncomputable def odds (x : ℝ) : ℝ := log x - log (1 - x)

/-- The way back. -/
noncomputable def ageOfOdds (z : ℝ) : ℝ := (1 + exp (-z))⁻¹

lemma ageOfOdds_in (z : ℝ) : ageOfOdds z ∈ Ioo (0 : ℝ) 1 := by
  have := exp_pos (-z)
  exact ⟨by unfold ageOfOdds; positivity, by unfold ageOfOdds; exact inv_lt_one_of_one_lt₀ (by linarith)⟩

lemma ageOfOdds_odds (hx : x ∈ Ioo (0 : ℝ) 1) : ageOfOdds (odds x) = x := by
  have h1 : 0 < 1 - x := by linarith [hx.2]
  have h0 := hx.1
  unfold ageOfOdds odds
  rw [neg_sub, exp_sub, exp_log h1, exp_log h0]; field_simp; ring

lemma odds_slope (hx : x ∈ Ioo (0 : ℝ) 1) : HasDerivAt odds ((x * (1 - x))⁻¹) x := by
  have h1 : 1 - x ≠ 0 := by linarith [hx.2]
  have h0 := hx.1.ne'
  have := (hasDerivAt_log h0).sub (((hasDerivAt_id x).const_sub 1).log h1)
  exact this.congr_deriv (by simp only [id]; field_simp; ring)

lemma odds_mono : StrictMonoOn odds (Ioo 0 1) := fun x hx y hy h => by
  have a := log_lt_log hx.1 h
  have b := log_lt_log (by linarith [hy.2] : 0 < 1 - y) (by linarith : 1 - y < 1 - x)
  unfold odds; linarith

/-- `x (1 - x)` times the density: the density of the odds. -/
noncomputable def oddsDens (a b z : ℝ) : ℝ := ageOfOdds z * (1 - ageOfOdds z) * betaDens a b (ageOfOdds z)

lemma surv_continuous (ha : 0 < a) (hb : 0 < b) : ContinuousOn (betaSurv a b) (Ici 0) := by
  have i := (beta_integrable (v := (a, b)) ⟨ha, hb⟩).1
  have c := intervalIntegral.continuous_primitive (fun p q => i.intervalIntegrable) 0
  refine (continuous_const.sub c (f := fun _ => (1 : ℝ))).continuousOn.congr fun x hx => ?_
  have h0 := surv_one ha hb
  unfold betaSurv at *
  have hx : 0 ≤ x := hx
  change _ = 1 - ∫ y in (0 : ℝ)..x, betaDens a b y
  rw [intervalIntegral.integral_of_le hx, ← h0, ← Ioc_union_Ioi_eq_Ioi hx, setIntegral_union (Ioc_disjoint_Ioi le_rfl) measurableSet_Ioi i.integrableOn i.integrableOn, add_sub_cancel_left]

lemma surv_slope (ha : 0 < a) (hb : 0 < b) (hx : x ∈ Ioo (0 : ℝ) 1) : HasDerivAt (betaSurv a b) (-betaDens a b x) x := by
  have hv : (a, b) ∈ Both := ⟨ha, hb⟩
  have i := (beta_integrable hv).1
  have co : ContinuousOn (betaDens a b) (Ioo 0 1) := by
    refine ContinuousOn.congr ?_ fun y hy => dens_inside hv hy
    exact ((ages_cont (a, b)).rexp).div_const _
  have ca : ContinuousAt (betaDens a b) x := co.continuousAt (isOpen_Ioo.mem_nhds hx)
  have d := (intervalIntegral.integral_hasDerivAt_right (a := 0) (b := x) i.intervalIntegrable i.aestronglyMeasurable.stronglyMeasurableAtFilter ca).const_sub 1
  refine d.congr_of_eventuallyEq ?_
  filter_upwards [isOpen_Ioo.mem_nhds hx] with y hy
  have h0 := surv_one ha hb
  unfold betaSurv at *
  rw [intervalIntegral.integral_of_le hy.1.le, ← h0, ← Ioc_union_Ioi_eq_Ioi hy.1.le, setIntegral_union (Ioc_disjoint_Ioi le_rfl) measurableSet_Ioi i.integrableOn i.integrableOn, add_sub_cancel_left]

/-- The odds of a Beta have a strictly log-concave density. -/
lemma odds_law (ha : 0 < a) (hb : 0 < b) : LogConcaveLaw (fun z => 1 - betaSurv a b (ageOfOdds z)) (oddsDens a b) (fun z => a - (a + b) * ageOfOdds z) := by
  have hv : (a, b) ∈ Both := ⟨ha, hb⟩
  have dσ : ∀ z, HasDerivAt ageOfOdds (ageOfOdds z * (1 - ageOfOdds z)) z := fun z => logistic_law.density z
  have form : ∀ z, oddsDens a b z = exp (a * log (ageOfOdds z) + b * log (1 - ageOfOdds z)) / ProbabilityTheory.beta a b := fun z => by
    have hz := ageOfOdds_in z
    have h1 : 0 < 1 - ageOfOdds z := by linarith [hz.2]
    unfold oddsDens
    rw [show betaDens a b (ageOfOdds z) = _ from dens_inside hv hz]
    unfold ages
    rw [show a * log (ageOfOdds z) + b * log (1 - ageOfOdds z) = log (ageOfOdds z) + log (1 - ageOfOdds z) + ((a - 1) * log (ageOfOdds z) + (b - 1) * log (1 - ageOfOdds z)) by ring, exp_add (log (ageOfOdds z) + log (1 - ageOfOdds z)), exp_add (log (ageOfOdds z)) (log (1 - ageOfOdds z)), exp_log hz.1, exp_log h1]
    ring
  exact {
    density := fun z => by
      have := ((surv_slope ha hb (ageOfOdds_in z)).comp z (dσ z)).const_sub 1
      exact this.congr_deriv (by unfold oddsDens; ring)
    slope := fun z => by
      have hz := ageOfOdds_in z
      have h1 : 1 - ageOfOdds z ≠ 0 := by linarith [hz.2]
      have e : oddsDens a b = fun z => exp (a * log (ageOfOdds z) + b * log (1 - ageOfOdds z)) / ProbabilityTheory.beta a b := funext form
      have d := ((((dσ z).log hz.1.ne').const_mul a).add ((((dσ z).const_sub 1).log h1).const_mul b)).exp.div_const (ProbabilityTheory.beta a b)
      rw [form z]
      nth_rewrite 1 [e]
      exact d.congr_deriv (by have := hz.1.ne'; simp only [Pi.add_apply]; field_simp; ring)
    pos := fun z => by rw [form]; exact div_pos (exp_pos _) (beta_eq hv).1
    falls := fun x y h => by
      have : ageOfOdds x ≤ ageOfOdds y := (logistic_law.strictMono.monotone h)
      simp only; nlinarith
    low := by
      have c := (surv_continuous ha hb 0 (mem_Ici.2 le_rfl)).tendsto
      have k : Tendsto ageOfOdds atBot (𝓝[Ici 0] 0) := tendsto_nhdsWithin_iff.2 ⟨logistic_law.low, Eventually.of_forall fun z => (ageOfOdds_in z).1.le⟩
      have := (c.comp k).const_sub 1
      rw [surv_one ha hb, sub_self] at this; exact this
    high := by
      have c := (surv_continuous ha hb 1 (mem_Ici.2 zero_le_one)).tendsto
      have k : Tendsto ageOfOdds atTop (𝓝[Ici 0] 1) := tendsto_nhdsWithin_iff.2 ⟨logistic_law.high, Eventually.of_forall fun z => (ageOfOdds_in z).1.le⟩
      have := (c.comp k).const_sub 1
      rw [surv_gone ha hb le_rfl, sub_zero] at this; exact this }

/-! ## The rows -/

lemma lik_eq (h : ∀ row ∈ rows, InUnit row) (hs : ∀ row ∈ rows, Sided (Ioo 0 1) row) {v : ℝ × ℝ} (hv : v ∈ Both) : betaLogLik rows v.1 v.2 = markLik (marks (Ioo 0 1) rows) fun x => 1 - betaSurv v.1 v.2 x :=
  lik_marks beta_family (beta_inAges h) hs ⟨v, hv⟩

lemma chances (ha : 0 < a) (hb : 0 < b) (hx : x ∈ Ioo (0 : ℝ) 1) : 0 < 1 - betaSurv a b x ∧ 1 - betaSurv a b x < 1 := by
  have h1 := surv_pos ha hb hx
  have h2 := surv_falls ha hb (Or.inl rfl) hx.1
  rw [surv_one ha hb] at h2
  constructor <;> linarith

lemma crossed_of (h : ∀ row ∈ rows, InUnit row) (hs : ∀ row ∈ rows, Sided (Ioo 0 1) row) (hno : ¬OneAgeIn rows) : Crossed (marks (Ioo 0 1) rows) :=
  marks_crossed ordConnected_Ioo ⟨1 / 2, by norm_num, by norm_num⟩ (beta_inAges h) hs hno

/-- **Theorem 2 (ii)** of gamma_beta_gompertz.rst for the Beta, the second half: units found failed whose mean `log(x / (1 - x))` is at most that of those still running. -/
lemma beta_below (h : ∀ row ∈ rows, InUnit row) (hs : ∀ row ∈ rows, Sided (Ioo 0 1) row) (hno : ¬OneAgeIn rows) (mean : failMean (marks (Ioo 0 1) rows) odds ≤ runMean (marks (Ioo 0 1) rows) odds) {v : ℝ × ℝ} (hv : v ∈ Both) :
    betaLogLik rows v.1 v.2 < flatLik (marks (Ioo 0 1) rows) := by
  have hin := beta_inAges h
  have c := crossed_of h hs hno
  have L := odds_law hv.1 hv.2
  have falls : StrictAnti fun z => v.1 - (v.1 + v.2) * ageOfOdds z := fun x y h => by
    have : ageOfOdds x < ageOfOdds y := logistic_law.strictMono h
    have := hv.1; have := hv.2
    simp only; nlinarith
  have b := spread_below (marks_fair hin) c (y := odds) (fun q hq r hr k => odds_mono (marks_in hin hs q hq) (marks_in hin hs r hr) k) (fun u => ⟨L.F_pos u, L.F_lt_one u⟩) L.strictMono (L.log_below_strictConcave falls) (L.log_above_strictConcave falls)
    (fun z => (L.density z).differentiableAt) mean
  rw [lik_eq h hs hv]
  refine lt_of_eq_of_lt ?_ b
  unfold markLik
  refine congrArg List.sum (List.map_congr_left fun q hq => ?_)
  simp only; rw [ageOfOdds_odds (marks_in hin hs q hq)]

/-- An age that explains a one-sided row is on its side. -/
lemma explained_mark {row : Row} (h : InUnit row) (hs : Sided (Ioo 0 1) row) {t : ℝ} (ht : (asFailed row).Explained t) : (0 < failWeight (Ioo 0 1) row → t ≤ ageOf (Ioo 0 1) row) ∧ (0 < runWeight (Ioo 0 1) row → ageOf (Ioo 0 1) row ≤ t) := by
  obtain ⟨m, o⟩ := sided_age (beta_inAges (rows := [row]) (fun q hq => by rw [List.mem_singleton.1 hq]; exact h) row (by simp)) hs
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => exact absurd o id
  | running x => exact ⟨fun w => absurd w (lt_irrefl _), fun _ => ht.1⟩
  | failedBy x => exact ⟨fun _ => ht.2.trans (min_le_left _ _), fun w => absurd w (lt_irrefl _)⟩
  | failedBetween c d =>
    constructor
    · intro w
      have hd : d ∈ Ioo (0 : ℝ) 1 := by by_contra k; simp [failWeight, k] at w
      rw [← o.2 hd]; exact ht.2.trans (min_le_left _ _)
    · intro w
      have hc : c ∈ Ioo (0 : ℝ) 1 := by by_contra k; simp [runWeight, k] at w
      rw [← o.1 hc]; exact ht.1

/-- `N → ∞`: the law gathers at one age, and as no age from 0 to 1 explains every row the log-likelihood falls without limit. -/
lemma beta_sharp_low (h : ∀ row ∈ rows, InUnit row) (hn : ¬∃ t, ∀ r ∈ (asData rows).failed, r.1.Explained t) (e : ℝ) : ∃ R : ℝ, ∀ a b : ℝ, 0 < a → 0 < b → R ≤ a + b → betaLogLik rows a b < e := by
  have hl : ∀ r ∈ (asData rows).failed, r.1.Legal (Ioo 0 1) := fun r hr => by obtain ⟨row, hm, rfl⟩ := List.mem_map.1 hr; exact legal_same (h row hm)
  have hw : ∀ r ∈ (asData rows).failed, 0 < r.2 := fun r hr => by obtain ⟨row, hm, rfl⟩ := List.mem_map.1 hr; exact (h row hm).1.1.1
  have val : ∀ a b : ℝ, 0 < a → 0 < b → betaLogLik rows a b = ((asData rows).failed.map fun r => r.2 * GammaBetaGompertzBetaWays.ls a b r.1).sum := fun a b ha hb => lik_same h ha hb
  set W := ((asData rows).failed.map Prod.snd).sum with hWd
  obtain ⟨C, N0, C0, N1, H⟩ := GammaBetaGompertzBetaWays.common hl
  have sharp : ∃ R : ℝ, ∀ a b : ℝ, 0 < a → 0 < b → a / (a + b) ∈ Icc (0 : ℝ) 1 → R ≤ a + b → betaLogLik rows a b < e := by
    refine isCompact_Icc.induction_on (p := fun s => ∃ R : ℝ, ∀ a b : ℝ, 0 < a → 0 < b → a / (a + b) ∈ s → R ≤ a + b → betaLogLik rows a b < e) ⟨0, fun a b _ _ h => absurd h (notMem_empty _)⟩ ?_ ?_ ?_
    · rintro s t hst ⟨R, h⟩; exact ⟨R, fun a b ha hb hm => h a b ha hb (hst hm)⟩
    · rintro s t ⟨R, h⟩ ⟨R', h'⟩
      exact ⟨max R R', fun a b ha hb hm hR => hm.elim (fun hm => h a b ha hb hm ((le_max_left _ _).trans hR)) fun hm => h' a b ha hb hm ((le_max_right _ _).trans hR)⟩
    · intro t ht
      push Not at hn
      obtain ⟨r0, m0, hr0⟩ := hn t
      obtain ⟨C', N0', d, C0', N1', d0, h'⟩ := GammaBetaGompertzBetaWays.row_away (hl r0 m0) ht hr0
      obtain ⟨R, hR⟩ := GammaBetaGompertzBetaWays.end_low W (max C C') (mul_pos (hw r0 m0) (pow_pos d0 2)) e
      refine ⟨_, mem_nhdsWithin_of_mem_nhds (Metric.ball_mem_nhds t d0), max R (max N0 N0'), fun a b ha hb hm hN => ?_⟩
      have hm : |a / (a + b) - t| < d := by rwa [Metric.mem_ball, Real.dist_eq] at hm
      have n1 := ((le_max_left _ _).trans (le_max_right _ _)).trans hN
      have n2 := ((le_max_right _ _).trans (le_max_right _ _)).trans hN
      rw [val a b ha hb]
      refine (GammaBetaGompertzBetaWays.sum_le_less hw (U := max C C' + log (a + b)) (D := d ^ 2 * (a + b)) (fun r hr => (H r hr a b ha hb n1).trans (add_le_add (le_max_left _ _) le_rfl)) m0 ((h' a b ha hb n2 hm).trans (by linarith [le_max_right C C']))).trans_lt ?_
      have := hR (a + b) ((le_max_left _ _).trans hN)
      rw [mul_assoc] at this; exact this
  obtain ⟨R, hR⟩ := sharp
  exact ⟨R, fun a b ha hb hN => hR a b ha hb ⟨by positivity, by rw [div_le_one (by positivity)]; linarith⟩ hN⟩

/-- The integral of `1 / (u (1 - u))` between two ages. -/
lemma odds_integral {x y : ℝ} (hx : x ∈ Ioo (0 : ℝ) 1) (hy : y ∈ Ioo (0 : ℝ) 1) (hxy : x ≤ y) : IntegrableOn (fun u : ℝ => (u * (1 - u))⁻¹) (Ioc x y) ∧ ∫ u in Ioc x y, (u * (1 - u))⁻¹ = odds y - odds x := by
  have ins : ∀ u ∈ uIcc x y, u ∈ Ioo (0 : ℝ) 1 := fun u hu => by rw [uIcc_of_le hxy] at hu; exact ⟨hx.1.trans_le hu.1, hu.2.trans_lt hy.2⟩
  have n0 : ∀ u ∈ uIcc x y, u * (1 - u) ≠ 0 := fun u hu => by
    have h1 := (ins u hu).1
    have h2 : 0 < 1 - u := by linarith [(ins u hu).2]
    exact (mul_pos h1 h2).ne'
  have c0 : ContinuousOn (fun u : ℝ => u * (1 - u)) (uIcc x y) := by fun_prop
  have co : ContinuousOn (fun u : ℝ => (u * (1 - u))⁻¹) (uIcc x y) := c0.inv₀ n0
  have i : IntervalIntegrable (fun u : ℝ => (u * (1 - u))⁻¹) volume x y := co.intervalIntegrable
  have key := intervalIntegral.integral_eq_sub_of_hasDerivAt (f := odds) (f' := fun u : ℝ => (u * (1 - u))⁻¹) (fun u hu => odds_slope (ins u hu)) i
  rw [intervalIntegral.integral_of_le hxy] at key
  exact ⟨(intervalIntegrable_iff_integrableOn_Ioc_of_le hxy).1 i, key⟩

lemma chance_diff (ha : 0 < a) (hb : 0 < b) {x y : ℝ} (hx : x ∈ Ioo (0 : ℝ) 1) (hxy : x ≤ y) : betaSurv a b x - betaSurv a b y = ∫ u in Ioc x y, betaDens a b u := by
  have i := (beta_integrable (v := (a, b)) ⟨ha, hb⟩).1
  unfold betaSurv
  rw [← Ioc_union_Ioi_eq_Ioi hxy, setIntegral_union (Ioc_disjoint_Ioi le_rfl) measurableSet_Ioi i.integrableOn i.integrableOn, add_sub_cancel_right]

/-- Outside a closed and bounded set of `a, b > 0` the log-likelihood of one-sided rows is below any number above `E`. -/
lemma beta_flat_ways (h : ∀ row ∈ rows, InUnit row) (hs : ∀ row ∈ rows, Sided (Ioo 0 1) row) (hno : ¬OneAgeIn rows) (e : ℝ) (he : flatLik (marks (Ioo 0 1) rows) < e) :
    ∃ K ⊆ Both, IsCompact K ∧ ∀ v ∈ Both, v ∉ K → betaLogLik rows v.1 v.2 < e := by
  have hin := beta_inAges h
  have fair := marks_fair hin
  have c := crossed_of h hs hno
  have mem := marks_in hin hs
  obtain ⟨f0, r0, -, -⟩ := share_in fair c
  obtain ⟨D, D0, hD⟩ := GammaBetaGompertzGammaOneSided.list_bound (marks (Ioo 0 1) rows) fun q => odds q.1
  obtain ⟨R, hR⟩ := beta_sharp_low h (by
    rintro ⟨t, ht⟩
    -- the marks that cross
    obtain ⟨q, hq, r, hr, h1, h2, lt⟩ := c
    obtain ⟨row1, m1, rfl⟩ := List.mem_map.1 hq
    obtain ⟨row2, m2, rfl⟩ := List.mem_map.1 hr
    have t1 := ht _ (List.mem_map.2 ⟨row1, m1, rfl⟩)
    have t2 := ht _ (List.mem_map.2 ⟨row2, m2, rfl⟩)
    exact absurd ((explained_mark (h row2 m2) (hs row2 m2) t2).2 h2) (not_le.2 (lt.trans_le' ((explained_mark (h row1 m1) (hs row1 m1) t1).1 h1)))) e
  obtain ⟨C, C0, hC⟩ := GammaBetaGompertzBetaWays.dens_flat R
  set W := fails (marks (Ioo 0 1) rows) + runs (marks (Ioo 0 1) rows) with hW
  have hW0 : 0 < W := by linarith
  set g := e - flatLik (marks (Ioo 0 1) rows) with hg
  have g0 : 0 < g := by linarith
  set η := g / (2 * (W * C * (2 * D + 1))) with hη
  have η0 : 0 < η := by positivity
  refine ⟨Icc η R ×ˢ Icc η R, fun v hv => ⟨η0.trans_le hv.1.1, η0.trans_le hv.2.1⟩, isCompact_Icc.prod isCompact_Icc, ?_⟩
  rintro ⟨a, b⟩ ⟨ha, hb⟩ hK
  simp only at ha hb
  rcases le_or_gt R (a + b) with hN | hN
  · exact hR a b ha hb hN
  · have h1 : a ≤ R := by linarith
    have h2 : b ≤ R := by linarith
    have hm : min a b < η := by
      by_contra h; push Not at h
      exact hK ⟨⟨h.trans (min_le_left _ _), h1⟩, h.trans (min_le_right _ _), h2⟩
    have m0 : 0 < min a b := lt_min ha hb
    have k := nearly_flat fair c (F := fun x => 1 - betaSurv a b x) (fun q hq => chances ha hb (mem q hq)) (η := C * min a b * (2 * D)) (by positivity) fun q hq r hr => by
      have d1 := abs_le.1 (hD q hq)
      have d2 := abs_le.1 (hD r hr)
      rcases le_total q.1 r.1 with o | o
      · have : betaSurv a b r.1 ≤ betaSurv a b q.1 := by
          rcases eq_or_lt_of_le o with k | k
          · rw [k]
          · exact (surv_falls ha hb (Or.inr (mem q hq)) k).le
        have : 0 ≤ C * min a b * (2 * D) := by positivity
        linarith
      · obtain ⟨i, ei⟩ := odds_integral (mem r hr) (mem q hq) o
        have := setIntegral_mono_on ((beta_integrable (v := (a, b)) ⟨ha, hb⟩).1.integrableOn (s := Ioc r.1 q.1)) (i.const_mul (C * min a b)) measurableSet_Ioc fun u hu => hC a b ha hb h1 h2 u ⟨(mem r hr).1.trans hu.1, hu.2.trans_lt (mem q hq).2⟩
        rw [← chance_diff ha hb (mem r hr) o, integral_const_mul, ei] at this
        have : C * min a b * (odds q.1 - odds r.1) ≤ C * min a b * (2 * D) := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
        linarith
    rw [lik_eq h hs (v := (a, b)) ⟨ha, hb⟩]
    refine k.trans_lt ?_
    have u1 : W * (C * min a b * (2 * D)) ≤ W * C * (2 * D + 1) * min a b := by nlinarith [mul_pos (mul_pos hW0 C0) m0]
    have u2 : W * C * (2 * D + 1) * min a b < W * C * (2 * D + 1) * η := mul_lt_mul_of_pos_left hm (by positivity)
    have u3 : W * C * (2 * D + 1) * η = g / 2 := by rw [hη]; field_simp
    linarith

/-- With `a + b = N` some Beta has any chance to outlive an age. -/
lemma split_for {N : ℝ} (hN : 0 < N) (ht : t ∈ Ioo (0 : ℝ) 1) {p : ℝ} (h0 : 0 < p) (h1 : p < 1) : ∃ a, 0 < a ∧ a < N ∧ betaSurv a (N - a) t = p := by
  have t0 := ht.1
  have t1 : 0 < 1 - t := by linarith [ht.2]
  have q0 : 0 < 1 - p := by linarith
  set α := N * (t * p / 2) with hα
  set β := N * (1 - (1 - t) * (1 - p) / 2) with hβ
  have a0 : 0 < α := by positivity
  have ab : α < β := mul_lt_mul_of_pos_left (by nlinarith) hN
  have bN : β < N := by rw [hβ]; nlinarith [mul_pos hN (mul_pos t1 q0)]
  have low : betaSurv α (N - α) t ≤ p := by
    refine (outlive_le a0 (by linarith) t0).trans ?_
    rw [add_sub_cancel, hα]
    have : N * (t * p / 2) / N / t = p / 2 := by field_simp
    rw [this]; linarith
  have high : p ≤ betaSurv β (N - β) t := by
    have := fail_le (a0.trans ab) (by linarith : 0 < N - β) ht
    rw [add_sub_cancel, hβ] at this
    have e : (N - N * (1 - (1 - t) * (1 - p) / 2)) / N / (1 - t) = (1 - p) / 2 := by field_simp; ring
    rw [e, ← hβ] at this; linarith
  have c : ContinuousOn (fun a => betaSurv a (N - a) t) (Icc α β) := (surv_cont ht).comp (f := fun a : ℝ => (a, N - a)) (by fun_prop) fun a ha => ⟨a0.trans_le ha.1, by linarith [ha.2]⟩
  obtain ⟨a, m, e⟩ := intermediate_value_Icc ab.le c ⟨low, high⟩
  exact ⟨a, a0.trans_le m.1, m.2.trans_lt bN, e⟩

/-- `x (1 - x)` times the density at two ages. -/
lemma dens_ratio (ha : 0 < a) (hb : 0 < b) {x y : ℝ} (hx : x ∈ Ioo (0 : ℝ) 1) (hy : y ∈ Ioo (0 : ℝ) 1) :
    betaDens a b y = betaDens a b x * (x * (1 - x)) * exp (a * (log y - log x) + b * (log (1 - y) - log (1 - x))) * (y * (1 - y))⁻¹ := by
  have x1 : 0 < 1 - x := by linarith [hx.2]
  have y1 : 0 < 1 - y := by linarith [hy.2]
  rw [show betaDens a b y = _ from dens_inside (v := (a, b)) ⟨ha, hb⟩ hy, show betaDens a b x = _ from dens_inside (v := (a, b)) ⟨ha, hb⟩ hx]
  have f : ∀ {z : ℝ}, 0 < z → 0 < 1 - z → exp (ages (a, b) z) = exp (a * log z + b * log (1 - z)) * (z * (1 - z))⁻¹ := fun {z} h0 h1 => by
    rw [show a * log z + b * log (1 - z) = ages (a, b) z + (log z + log (1 - z)) by unfold ages; ring, exp_add, exp_add (log z), exp_log h0, exp_log h1]
    field_simp
  rw [f hx.1 x1, f hy.1 y1, show a * log y + b * log (1 - y) = (a * log x + b * log (1 - x)) + (a * (log y - log x) + b * (log (1 - y) - log (1 - x))) by ring, exp_add (a * log x + b * log (1 - x))]
  have := hx.1.ne'
  field_simp

/-- Betas of small `a + b`, by which the share found failed fails by the first age: they spread out flat, like `log(x / (1 - x))`. -/
lemma beta_flattens {Q : List Mark} (h : Fair Q) (c : Crossed Q) (mem : ∀ q ∈ Q, q.1 ∈ Ioo (0 : ℝ) 1) :
    ∃ x₁, Flattens Both (fun v x => 1 - betaSurv v.1 v.2 x) Q fun x => odds x - odds x₁ := by
  obtain ⟨-, -, p0, p1⟩ := share_in h c
  obtain ⟨q₁, hq₁, first⟩ := first_age c
  set x₁ := q₁.1
  have hx₁ := mem _ hq₁
  have x₁1 : 0 < 1 - x₁ := by linarith [hx₁.2]
  have x₁0 := hx₁.1
  have ex : ∀ N : ℝ, ∃ a, 0 < N → 0 < a ∧ a < N ∧ betaSurv a (N - a) x₁ = 1 - share Q := fun N => by
    by_cases hN : 0 < N
    · obtain ⟨a, ha⟩ := split_for hN hx₁ (by linarith : 0 < 1 - share Q) (by linarith); exact ⟨a, fun _ => ha⟩
    · exact ⟨0, fun h => absurd h hN⟩
  choose a ha using ex
  obtain ⟨C, C0, hC⟩ := GammaBetaGompertzBetaWays.dens_flat 1
  have pos : ∀ N, 0 < N → 0 < betaDens (a N) (N - a N) x₁ * (x₁ * (1 - x₁)) := fun N hN => mul_pos (GammaBetaGompertzBetaOneAge.dens_pos (ha N hN).1 (by linarith [(ha N hN).2.1]) hx₁) (by positivity)
  have id0 : Tendsto (fun N : ℝ => N) (𝓝[>] 0) (𝓝 0) := tendsto_nhdsWithin_of_tendsto_nhds tendsto_id
  refine ⟨x₁, flattens_of (l := 𝓝[>] (0 : ℝ)) (m := fun N => (a N, N - a N)) (ε := fun N => betaDens (a N) (N - a N) x₁ * (x₁ * (1 - x₁))) ?_ ?_ ?_ fun q hq => ?_⟩
  · filter_upwards [self_mem_nhdsWithin] with N hN using ⟨(ha N hN).1, by have := (ha N hN).2.1; simp only; linarith⟩
  · filter_upwards [self_mem_nhdsWithin] with N hN using pos N hN
  · have l : Tendsto (fun N : ℝ => C * N) (𝓝[>] 0) (𝓝 0) := by simpa using id0.const_mul C
    refine squeeze_zero' (by filter_upwards [self_mem_nhdsWithin] with N hN using (pos N hN).le) ?_ l
    filter_upwards [self_mem_nhdsWithin, nhdsWithin_le_nhds (gt_mem_nhds one_pos)] with N hN h1
    have hN : 0 < N := hN
    obtain ⟨b1, b2, -⟩ := ha N hN
    have := mul_le_mul_of_nonneg_right (hC (a N) (N - a N) b1 (by linarith) (by linarith) (by linarith) x₁ hx₁) (by positivity : 0 ≤ x₁ * (1 - x₁))
    rw [inv_mul_cancel_right₀ (by positivity)] at this
    exact this.trans (mul_le_mul_of_nonneg_left ((min_le_left _ _).trans b2.le) C0.le)
  · have hq0 := mem q hq
    have q1 : 0 < 1 - q.1 := by linarith [hq0.2]
    set D := odds q.1 - odds x₁ with hDd
    obtain ⟨i, ei⟩ := odds_integral hx₁ hq0 (first q hq)
    have D0 : 0 ≤ D := by
      rcases eq_or_lt_of_le (first q hq) with k | k
      · rw [hDd, ← k, sub_self]
      · exact (sub_pos.2 (odds_mono hx₁ hq0 k)).le
    set M := log q.1 - log x₁ with hM
    set M' := log (1 - x₁) - log (1 - q.1) with hM'
    have M0 : 0 ≤ M := sub_nonneg.2 (log_le_log x₁0 (first q hq))
    have M0' : 0 ≤ M' := sub_nonneg.2 (log_le_log q1 (by linarith [first q hq]))
    have low : Tendsto (fun N => D * exp (-(N * M'))) (𝓝[>] 0) (𝓝 D) := by
      have := ((by fun_prop : Continuous fun N : ℝ => D * exp (-(N * M'))).tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
      simpa using this
    have high : Tendsto (fun N => D * exp (N * M)) (𝓝[>] 0) (𝓝 D) := by
      have := ((by fun_prop : Continuous fun N : ℝ => D * exp (N * M)).tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
      simpa using this
    have form : ∀ N, 0 < N → D * exp (-(N * M')) ≤ (1 - betaSurv (a N) (N - a N) q.1 - share Q) / (betaDens (a N) (N - a N) x₁ * (x₁ * (1 - x₁))) ∧
        (1 - betaSurv (a N) (N - a N) q.1 - share Q) / (betaDens (a N) (N - a N) x₁ * (x₁ * (1 - x₁))) ≤ D * exp (N * M) := fun N hN => by
      obtain ⟨b1, b2, b3⟩ := ha N hN
      have b4 : 0 < N - a N := by linarith
      have g0 := pos N hN
      set g := betaDens (a N) (N - a N) x₁ * (x₁ * (1 - x₁))
      have e1 : 1 - betaSurv (a N) (N - a N) q.1 - share Q = ∫ u in Ioc x₁ q.1, betaDens (a N) (N - a N) u := by
        rw [← chance_diff b1 b4 hx₁ (first q hq), b3]; ring
      have j := (beta_integrable (v := (a N, N - a N)) ⟨b1, b4⟩).1.integrableOn (s := Ioc x₁ q.1)
      have ins : ∀ u ∈ Ioc x₁ q.1, u ∈ Ioo (0 : ℝ) 1 := fun u hu => ⟨x₁0.trans hu.1, hu.2.trans_lt hq0.2⟩
      rw [e1, le_div_iff₀ g0, div_le_iff₀ g0]
      constructor
      · have := setIntegral_mono_on (i.const_mul (exp (-(N * M')) * g)) j measurableSet_Ioc fun u hu => by
          have hu1 := ins u hu
          have w : 0 < 1 - u := by linarith [hu1.2]
          rw [dens_ratio b1 b4 hx₁ hu1, mul_comm (exp _) g]
          refine mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (exp_le_exp.2 ?_) g0.le) (inv_nonneg.2 (mul_pos hu1.1 w).le)
          have a1 : 0 ≤ log u - log x₁ := sub_nonneg.2 (log_le_log x₁0 hu.1.le)
          have a2 : log (1 - x₁) - log (1 - u) ≤ M' := by rw [hM']; linarith [log_le_log q1 (by linarith [hu.2] : 1 - q.1 ≤ 1 - u)]
          have a3 : 0 ≤ log (1 - x₁) - log (1 - u) := sub_nonneg.2 (log_le_log w (by linarith [hu.1]))
          have a4 := mul_nonneg b1.le a1
          have a5 : (N - a N) * (log (1 - x₁) - log (1 - u)) ≤ N * M' := mul_le_mul (by linarith) a2 a3 hN.le
          linarith
        rw [integral_const_mul, ei] at this; linarith
      · have := setIntegral_mono_on j (i.const_mul (exp (N * M) * g)) measurableSet_Ioc fun u hu => by
          have hu1 := ins u hu
          have w : 0 < 1 - u := by linarith [hu1.2]
          rw [dens_ratio b1 b4 hx₁ hu1, mul_comm (exp _) g]
          refine mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (exp_le_exp.2 ?_) g0.le) (inv_nonneg.2 (mul_pos hu1.1 w).le)
          have a1 : log u - log x₁ ≤ M := by rw [hM]; linarith [log_le_log hu1.1 hu.2]
          have a2 : 0 ≤ log u - log x₁ := sub_nonneg.2 (log_le_log x₁0 hu.1.le)
          have a3 : 0 ≤ log (1 - x₁) - log (1 - u) := sub_nonneg.2 (log_le_log w (by linarith [hu.1]))
          have a4 := mul_nonneg b4.le a3
          have a5 : a N * (log u - log x₁) ≤ N * M := mul_le_mul b2.le a1 a2 hN.le
          linarith
        rw [integral_const_mul, ei] at this; linarith
    exact tendsto_of_tendsto_of_tendsto_of_le_of_le' low high (by filter_upwards [self_mem_nhdsWithin] with N hN using (form N hN).1) (by filter_upwards [self_mem_nhdsWithin] with N hN using (form N hN).2)

/-- **Theorem 2 (ii)** of gamma_beta_gompertz.rst for the Beta. Every row says only on which side of an age between 0 and 1 its unit failed, and no age explains every row. There is a best Beta exactly when the units found failed have a higher mean `log(x / (1 - x))`, by weight, than those still running. -/
theorem beta_one_sided_best_iff (h : ∀ row ∈ rows, InUnit row) (hs : ∀ row ∈ rows, Sided (Ioo 0 1) row) (hno : ¬OneAgeIn rows) :
    (∃ a b, 0 < a ∧ 0 < b ∧ ∀ a' b', 0 < a' → 0 < b' → betaLogLik rows a' b' ≤ betaLogLik rows a b) ↔ runMean (marks (Ioo 0 1) rows) odds < failMean (marks (Ioo 0 1) rows) odds := by
  have hin := beta_inAges h
  have fair := marks_fair hin
  have c := crossed_of h hs hno
  obtain ⟨x₁, f⟩ := beta_flattens fair c (marks_in hin hs)
  have lik : ∀ v ∈ Both, betaLogLik rows v.1 v.2 = markLik (marks (Ioo 0 1) rows) fun x => 1 - betaSurv v.1 v.2 x := fun v hv => lik_eq h hs hv
  have level := best_iff_level (U := Both) (G := fun v x => 1 - betaSurv v.1 v.2 x) fair c f ((lik_cont h).congr fun v hv => (lik v hv).symm) (fun e he => by
    obtain ⟨K, h1, h2, h3⟩ := beta_flat_ways h hs hno e he
    exact ⟨K, h1, h2, fun p hp hn => by rw [← lik p hp]; exact h3 p hp hn⟩)
  have same : (∃ a b, 0 < a ∧ 0 < b ∧ ∀ a' b', 0 < a' → 0 < b' → betaLogLik rows a' b' ≤ betaLogLik rows a b) ↔ ∃ v ∈ Both, ∀ w ∈ Both, (markLik (marks (Ioo 0 1) rows) fun x => 1 - betaSurv w.1 w.2 x) ≤ markLik (marks (Ioo 0 1) rows) fun x => 1 - betaSurv v.1 v.2 x := by
    constructor
    · rintro ⟨a, b, ha, hb, best⟩
      exact ⟨(a, b), ⟨ha, hb⟩, fun w hw => by rw [← lik w hw, ← lik (a, b) ⟨ha, hb⟩]; exact best _ _ hw.1 hw.2⟩
    · rintro ⟨v, hv, best⟩
      exact ⟨v.1, v.2, hv.1, hv.2, fun a' b' h1 h2 => by have := best (a', b') ⟨h1, h2⟩; rwa [← lik v hv, ← lik (a', b') ⟨h1, h2⟩] at this⟩
  rw [same, level]
  constructor
  · rintro ⟨v, hv, k⟩
    by_contra hn
    rw [← lik v hv] at k
    exact absurd (beta_below h hs hno (not_lt.1 hn) hv) (not_lt.2 k)
  · intro m
    obtain ⟨v, hv, k⟩ := flat_beaten fair c f ((gain_iff fair c odds (odds x₁)).2 m)
    exact ⟨v, hv, k.le⟩

end Surpyval.GammaBetaGompertzBetaOneSided

#print axioms Surpyval.GammaBetaGompertzBetaOneSided.beta_one_sided_best_iff
