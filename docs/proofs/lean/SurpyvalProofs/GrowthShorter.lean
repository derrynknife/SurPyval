import SurpyvalProofs.GrowthSpans

/-!
# Growth models: a shorter interval has the lower variance

Lemma 3 of `docs/proofs/growth.rst` for the laws of the models: with the weights of the rate, the variance of `z` over the times from `l` to `r` is at most that over the longer time from `a` to `e` (`vr_shorter`), and less if it is shorter, but for a power law with both from the time 0. For all but `YamadaDelayedS` it depends on the width of the span alone and rises with it (`vr_width`).
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.GrowthShorter

open GrowthMeans GrowthRates GrowthCut GrowthSpans

variable {K : Kind} {a e l r s : ℝ}

/-- The density at the shape `s` over the times from `a` to `e`. -/
noncomputable def dens (K : Kind) (a e s : ℝ) : ℝ → ℝ := (span K a e).set.indicator fun z => rho K z * exp (s * z)

lemma set_convex (p : Span) : Convex ℝ p.set := by
  unfold Span.set; split
  · exact convex_Iio _
  · exact convex_Ioo _ _

lemma dens_moment (h : Times a e) (hs : s ∈ Dm (fun z => z) (Tm K a e)) (n : ℕ) : Integrable fun z => z ^ n * dens K a e s z := by
  have i := (integrable_Tm h _).1 (integrable_pow_mul_exp_of_mem_interior_integrableExpSet hs n)
  rw [← integrable_indicator_iff (Span.meas _)] at i
  refine i.congr (Eventually.of_forall fun z => ?_)
  show _ = z ^ n * (span K a e).set.indicator (fun z => rho K z * exp (s * z)) z
  by_cases hz : z ∈ (span K a e).set
  · rw [indicator_of_mem hz, indicator_of_mem hz]; ring
  · rw [indicator_of_notMem hz, indicator_of_notMem hz, mul_zero]

lemma dens_bow (h : Times a e) (hs : s ∈ Dm (fun z => z) (Tm K a e)) : Bow (dens K a e s) where
  shape := by
    refine ⟨(span K a e).set, fun z => log (rho K z) + s * z, ?_, ?_⟩
    · have lin : ConcaveOn ℝ (span K a e).set fun z => s * z := ⟨set_convex _, fun x _ y _ p q _ _ _ => by simp only [smul_eq_mul]; linarith⟩
      refine ConcaveOn.add ?_ lin
      cases K with
      | yamada =>
        refine ⟨set_convex _, fun x hx y hy p q hp hq hpq => ?_⟩
        have p1 := (span_ok (K := .yamada) h).2 x hx
        have p2 := (span_ok (K := .yamada) h).2 y hy
        have := strictConcaveOn_log_Ioi.concaveOn.2 (show rho .yamada x ∈ Ioi (0:ℝ) from p1) (show rho .yamada y ∈ Ioi (0:ℝ) from p2) hp hq hpq
        simp only [smul_eq_mul, rho] at this ⊢
        rwa [show -(p * x + q * y) = p * -x + q * -y by ring]
      | goel => exact (show ConcaveOn ℝ _ (fun _ : ℝ => log (1:ℝ)) from concaveOn_const _ (set_convex _))
      | rayleigh => exact (show ConcaveOn ℝ _ (fun _ : ℝ => log (1:ℝ)) from concaveOn_const _ (set_convex _))
      | power => exact (show ConcaveOn ℝ _ (fun _ : ℝ => log (1:ℝ)) from concaveOn_const _ (set_convex _))
      | cox => exact (show ConcaveOn ℝ _ (fun _ : ℝ => log (1:ℝ)) from concaveOn_const _ (set_convex _))
    · unfold dens
      refine indicator_congr fun z hz => ?_
      rw [exp_add, exp_log ((span_ok h).2 z hz)]
  i0 := by simpa using dens_moment h hs 0
  i1 := by simpa using dens_moment h hs 1
  i2 := dens_moment h hs 2

/-- An integral over a shorter time. -/
lemma dens_integral (hl : Times l r) (sub : (span K l r).set ⊆ (span K a e).set) (g : ℝ → ℝ) : ∫ z in (span K l r).set, g z * dens K a e s z = ∫ z, g z * exp (s * z) ∂(Tm K l r) := by
  rw [integral_Tm hl]
  refine setIntegral_congr_fun (Span.meas _) fun z hz => ?_
  simp only [dens]; rw [indicator_of_mem (sub hz)]; ring

lemma vr_eq (h : Times a e) (hl : Times l r) (sub : (span K l r).set ⊆ (span K a e).set) (hs : s ∈ Dm (fun z => z) (Tm K a e)) (hs' : s ∈ Dm (fun z => z) (Tm K l r)) :
    vr (fun z => z) (Tm K l r) s = varOn (dens K a e s) (span K l r).set ∧ 0 < ∫ z in (span K l r).set, dens K a e s z := by
  have i0 := dens_integral (s := s) hl sub fun _ => 1
  have i1 := dens_integral (s := s) hl sub fun z => z
  simp only [one_mul] at i0
  have p := it_pos (Tm_ne hl) hs'
  have p0 : 0 < ∫ z in (span K l r).set, dens K a e s z := by rw [i0]; exact p
  refine ⟨?_, p0⟩
  rw [varOn_eq (dens_bow h hs) p0.ne', i0, i1, dens_integral (s := s) hl sub]
  rfl

lemma varOn_ae {f : ℝ → ℝ} {I I' : Set ℝ} (h : I =ᵐ[volume] I') : varOn f I = varOn f I' := by
  unfold varOn; rw [setIntegral_congr_set h, setIntegral_congr_set h, setIntegral_congr_set h]

lemma varOn_univ : varOn (dens K a e s) univ = varOn (dens K a e s) (span K a e).set := by
  have k : ∀ g : ℝ → ℝ, ∫ z, g z * dens K a e s z = ∫ z in (span K a e).set, g z * dens K a e s z := fun g => by
    rw [← integral_indicator (Span.meas _)]
    congr 1; funext z
    by_cases hz : z ∈ (span K a e).set
    · rw [indicator_of_mem hz]
    · rw [indicator_of_notMem hz]; unfold dens; rw [indicator_of_notMem hz, mul_zero]
  have k0 := k fun _ => 1
  simp only [one_mul] at k0
  unfold varOn; simp only [setIntegral_univ]; rw [k, k, k0]

/-- The span of a shorter time is within that of the longer, and shorter. -/
lemma span_sub (h : Times a e) (hl : Times l r) (h1 : a ≤ l) (h2 : r ≤ e) : (span K l r).hi ≤ (span K a e).hi ∧ (∀ p ∈ (span K a e).lo, ∃ p' ∈ (span K l r).lo, p ≤ p' ∧ (l ≠ a ∨ r ≠ e → p < p' ∨ (span K l r).hi < (span K a e).hi)) ∧
    ((span K a e).lo = none → l ≠ 0 → ∃ p', (span K l r).lo = some p') := by
  obtain ⟨a0, a1⟩ := h
  obtain ⟨l0, l1⟩ := hl
  have ne : l ≠ a ∨ r ≠ e → a < l ∨ r < e := fun h => h.imp (fun h => lt_of_le_of_ne h1 (Ne.symm h)) fun h => lt_of_le_of_ne h2 h
  cases K with
  | goel =>
    simp only [span, Option.mem_def, Option.some.injEq, exists_eq_left', forall_eq', reduceCtorEq, false_implies, and_true]
    refine ⟨by linarith, by linarith, fun h => (ne h).symm.imp (fun h => by linarith) fun h => by linarith⟩
  | yamada =>
    simp only [span, Option.mem_def, Option.some.injEq, exists_eq_left', forall_eq', reduceCtorEq, false_implies, and_true]
    refine ⟨by linarith, by linarith, fun h => (ne h).symm.imp (fun h => by linarith) fun h => by linarith⟩
  | rayleigh =>
    simp only [span, Option.mem_def, Option.some.injEq, exists_eq_left', forall_eq', reduceCtorEq, false_implies, and_true]
    refine ⟨by nlinarith, by nlinarith, fun h => (ne h).symm.imp (fun h => by nlinarith) fun h => by nlinarith⟩
  | cox =>
    simp only [span, Option.mem_def, Option.some.injEq, exists_eq_left', forall_eq', reduceCtorEq, false_implies, and_true]
    exact ⟨h2, h1, ne⟩
  | power =>
    simp only [span, Option.mem_def]
    refine ⟨log_le_log (by linarith) h2, fun p hp => ?_, fun _ hl => ⟨log l, ite_eq_right hl⟩⟩
    split_ifs at hp with ha
    have a0' : 0 < a := lt_of_le_of_ne a0 (Ne.symm ha)
    have hp : log a = p := Option.some.inj hp
    refine ⟨log l, ite_eq_right (by linarith), ?_, fun h => ?_⟩
    · rw [← hp]; exact log_le_log a0' h1
    · rw [← hp]; exact (ne h).imp (fun h => log_lt_log a0' h) fun h => log_lt_log (by linarith) h

lemma span_subset (h : Times a e) (hl : Times l r) (h1 : a ≤ l) (h2 : r ≤ e) : (span K l r).set ⊆ (span K a e).set := by
  obtain ⟨t1, t2, -⟩ := span_sub (K := K) h hl h1 h2
  intro z hz
  unfold Span.set at hz ⊢
  rcases ea : (span K a e).lo with _ | p
  · split at hz
    · exact (show z < _ from hz).trans_le t1
    · exact hz.2.trans_le t1
  · obtain ⟨p', hp', le, -⟩ := t2 p ea
    rw [show (span K l r).lo = some p' from hp'] at hz
    exact ⟨le.trans_lt hz.1, hz.2.trans_le t1⟩

lemma dens_nonneg (h : Times a e) (z : ℝ) : 0 ≤ dens K a e s z := indicator_nonneg (fun z hz => mul_nonneg ((span_ok h).2 z hz).le (exp_pos _).le) z

/-- An interval of the span has some of the law. -/
lemma dens_some (h : Times a e) (hs : s ∈ Dm (fun z => z) (Tm K a e)) {p q : ℝ} (hpq : p < q) {I : Set ℝ} (hI : MeasurableSet I) (sub : Ioo p q ⊆ I ∩ (span K a e).set) : 0 < ∫ z in I, dens K a e s z := by
  have i := (dens_bow h hs).i0
  rw [setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall fun z => dens_nonneg h z) i.integrableOn]
  refine lt_of_lt_of_le ?_ (measure_mono (show Ioo p q ⊆ Function.support (dens K a e s) ∩ I from fun z hz => ⟨?_, (sub hz).1⟩))
  · simp [Real.volume_Ioo, hpq]
  · have hz' := (sub hz).2
    show dens K a e s z ≠ 0
    unfold dens; rw [indicator_of_mem hz']
    exact (mul_pos ((span_ok h).2 z hz') (exp_pos _)).ne'

/-- **A shorter time has the lower variance** of `z`: Lemma 3 of growth.rst for the models. -/
theorem vr_shorter (h : Times a e) (hl : Times l r) (h1 : a ≤ l) (h2 : r ≤ e) (hs : s ∈ Dm (fun z => z) (Tm K a e)) (hs' : s ∈ Dm (fun z => z) (Tm K l r)) :
    vr (fun z => z) (Tm K l r) s ≤ vr (fun z => z) (Tm K a e) s ∧ ((K = .power → l ≠ 0) → (l ≠ a ∨ r ≠ e) → vr (fun z => z) (Tm K l r) s < vr (fun z => z) (Tm K a e) s) := by
  have sub := span_subset (K := K) h hl h1 h2
  obtain ⟨e1, p1⟩ := vr_eq h hl sub hs hs'
  obtain ⟨e2, p2⟩ := vr_eq (K := K) h h subset_rfl hs hs
  rw [e1, e2, ← varOn_univ]
  have bow := dens_bow h hs
  obtain ⟨t1, t2, t3⟩ := span_sub (K := K) h hl h1 h2
  have top0 : ∀ z > (span K a e).hi, dens K a e s z = 0 := fun z hz => by
    refine indicator_of_notMem (fun hm => ?_) _
    unfold Span.set at hm; split at hm
    · exact absurd hm (not_lt.2 (le_of_lt hz))
    · exact absurd hm.2 (not_lt.2 (le_of_lt hz))
  rcases eL : (span K l r).lo with _ | p'
  · -- no start: a power law from 0
    have eS : (span K l r).set = Iio (span K l r).hi := by unfold Span.set; rw [eL]
    have ae : (span K l r).set =ᵐ[volume] Iic (span K l r).hi := by rw [eS]; exact Iio_ae_eq_Iic
    have q1 : 0 < F0 (dens K a e s) (span K l r).hi := by unfold F0; rw [← setIntegral_congr_set ae]; exact p1
    rw [varOn_ae ae]
    refine ⟨(bow.cut_top q1).1, fun hp _ => ?_⟩
    exfalso
    cases K <;> simp only [span, reduceCtorEq] at eL
    split_ifs at eL with h0
    exact hp rfl h0
  · have eS : (span K l r).set = Ioo p' (span K l r).hi := by unfold Span.set; rw [eL]
    have ae : (span K l r).set =ᵐ[volume] Icc p' (span K l r).hi := by rw [eS]; exact Ioo_ae_eq_Icc
    have q1 : 0 < ∫ z in Icc p' (span K l r).hi, dens K a e s z := by rw [← setIntegral_congr_set ae]; exact p1
    rw [varOn_ae ae]
    obtain ⟨c1, c2, c3⟩ := growth_cut_variance bow q1
    refine ⟨c1, fun _ hne => ?_⟩
    have p'q : p' < (span K l r).hi := (span_ok hl).1 p' eL
    rcases eA : (span K a e).lo with _ | p
    · refine c3 ⟨_, top0⟩ (dens_some h hs (show p' - 1 < p' by linarith) measurableSet_Iio fun z hz => ⟨hz.2, ?_⟩)
      unfold Span.set; rw [eA]; exact hz.2.trans (p'q.trans_le t1)
    · obtain ⟨p'', hp'', le, str⟩ := t2 p eA
      have : p'' = p' := by rw [show (span K l r).lo = some p'' from hp''] at eL; exact Option.some.inj eL
      subst this
      have mem : ∀ z, z ∈ (span K a e).set ↔ p < z ∧ z < (span K a e).hi := fun z => by unfold Span.set; rw [eA]; exact Iff.rfl
      refine c2 ⟨p, (span K a e).hi, fun z hz => ?_⟩ ?_
      · have : z ∈ (span K a e).set := by by_contra hm; exact hz (indicator_of_notMem hm _)
        exact ⟨((mem z).1 this).1.le, ((mem z).1 this).2.le⟩
      · -- something is lost at one end
        have split : ∫ z, dens K a e s z = (∫ z in Icc p'' (span K l r).hi, dens K a e s z) + ∫ z in (Icc p'' (span K l r).hi)ᶜ, dens K a e s z := (integral_add_compl measurableSet_Icc bow.i0).symm
        have lost : 0 < ∫ z in (Icc p'' (span K l r).hi)ᶜ, dens K a e s z := by
          rcases str hne with g | g
          · exact dens_some h hs g measurableSet_Icc.compl fun z hz => ⟨fun hm => absurd hm.1 (not_le.2 hz.2), (mem z).2 ⟨hz.1, hz.2.trans (p'q.trans_le t1)⟩⟩
          · exact dens_some h hs g measurableSet_Icc.compl fun z hz => ⟨fun hm => absurd hm.2 (not_le.2 hz.1), (mem z).2 ⟨(le.trans_lt p'q).trans hz.1, hz.2⟩⟩
        linarith

end Surpyval.GrowthShorter

#print axioms Surpyval.GrowthShorter.vr_shorter
