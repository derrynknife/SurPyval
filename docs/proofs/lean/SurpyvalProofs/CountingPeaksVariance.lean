import SurpyvalProofs.CountingPeaksSpread

/-!
# The variance grows with the stretch

**Lemma 1** of `docs/proofs/counting_peaks.rst`, for any law with a log-concave density on an open interval (`spread_grows`). `spreadOn φ S` is the variance of the law with the density `exp (φ y)`, given that it is in `S`.
As the upper end `x` of a stretch moves out the variance has the slope `f x / P ((x - μ) ^ 2 - V)`, which is not below 0 by `second_moment`; the lower end is the mirror image.
-/

open Real Set Filter Topology MeasureTheory
open scoped Pointwise

namespace Surpyval.CountingPeaksVariance

open CountingPeaksSpread

variable {G : Set ℝ} {φ : ℝ → ℝ}

/-- The integral of `y ^ k` times the density over a stretch. -/
noncomputable def moment (φ : ℝ → ℝ) (S : Set ℝ) (k : ℕ) : ℝ := ∫ y in S, y ^ k * exp (φ y)

/-- The variance of the law, given that it is in `S`. -/
noncomputable def spreadOn (φ : ℝ → ℝ) (S : Set ℝ) : ℝ := moment φ S 2 / moment φ S 0 - (moment φ S 1 / moment φ S 0) ^ 2

lemma moment_zero (φ : ℝ → ℝ) (S : Set ℝ) : moment φ S 0 = mass φ S := by simp [moment, mass]

lemma part_density (h : Density G φ) {x : ℝ} (hx : x ∈ G) : Density (G ∩ Iio x) φ := by
  refine h.mono (h.op.inter isOpen_Iio) (h.oc.inter ordConnected_Iio) ?_ inter_subset_left
  obtain ⟨r, hr, hball⟩ := Metric.isOpen_iff.mp h.op x hx
  exact ⟨x - r / 2, hball (by rw [Metric.mem_ball, Real.dist_eq, sub_sub_cancel_left, abs_neg, abs_of_pos (by linarith)]; linarith), by simp only [mem_Iio]; linarith⟩

lemma moment_slope (h : Density G φ) (k : ℕ) {x : ℝ} (hx : x ∈ G) : HasDerivAt (fun x => moment φ (G ∩ Iio x) k) (x ^ k * exp (φ x)) x := by
  set F := G.indicator fun y => y ^ k * exp (φ y) with hF
  have iF : Integrable F := (integrable_indicator_iff h.op.measurableSet).2 (h.moments k)
  have e : ∀ t, moment φ (G ∩ Iio t) k = moment φ (G ∩ Iio x) k + ∫ y in x..t, F y := fun t => by
    have a : ∀ t, moment φ (G ∩ Iio t) k = ∫ y in Iic t, F y := fun t => by
      rw [integral_Iic_eq_integral_Iio, hF, setIntegral_indicator h.op.measurableSet, inter_comm]; rfl
    rw [a, a, ← intervalIntegral.integral_Iic_sub_Iic iF.integrableOn iF.integrableOn]; ring
  have c : ContinuousAt F x := by
    have a : ContinuousAt (fun y => y ^ k * exp (φ y)) x := ContinuousAt.mul (f := fun y : ℝ => y ^ k) (continuous_pow k).continuousAt ((h.cont x hx).continuousAt (h.op.mem_nhds hx)).rexp
    refine a.congr ?_
    filter_upwards [h.op.mem_nhds hx] with y hy
    rw [hF, indicator_of_mem hy]
  have d := intervalIntegral.integral_hasDerivAt_right (a := x) (b := x) iF.intervalIntegrable iF.aestronglyMeasurable.stronglyMeasurableAtFilter c
  rw [show (fun x => moment φ (G ∩ Iio x) k) = fun t => moment φ (G ∩ Iio x) k + ∫ y in x..t, F y from funext e]
  refine (d.const_add _).congr_deriv ?_
  rw [hF, indicator_of_mem hx]

/-- The slope of the variance in the upper end, and its sign. -/
lemma spread_slope (h : Density G φ) {x : ℝ} (hx : x ∈ G) : ∃ D, HasDerivAt (fun x => spreadOn φ (G ∩ Iio x)) D x ∧ 0 ≤ D ∧
    (D = 0 → G ∩ Iio x = Iio x ∧ ∃ c d, ∀ y ∈ G ∩ Iio x, φ y = c * y + d) := by
  have hp := part_density h hx
  have d0 := moment_slope h 0 hx
  have d1 := moment_slope h 1 hx
  have d2 := moment_slope h 2 hx
  have pos : 0 < moment φ (G ∩ Iio x) 0 := by rw [moment_zero]; exact mass_pos hp
  obtain ⟨key, eq⟩ := second_moment hp (x := x) fun y hy => hy.2
  rw [← moment_zero] at key eq
  have i0 := hp.moments 0
  have i1 := hp.moments 1
  have i2 := hp.moments 2
  have e1 : ∫ y in G ∩ Iio x, (x - y) * exp (φ y) = x * moment φ (G ∩ Iio x) 0 - moment φ (G ∩ Iio x) 1 := by
    have := integral_sub (i0.const_mul x) i1
    rw [integral_const_mul] at this
    refine Eq.trans (integral_congr_ae (Eventually.of_forall fun y => ?_)) this
    simp only; ring
  have e2 : ∫ y in G ∩ Iio x, (x - y) ^ 2 * exp (φ y) = x ^ 2 * moment φ (G ∩ Iio x) 0 - 2 * x * moment φ (G ∩ Iio x) 1 + moment φ (G ∩ Iio x) 2 := by
    have s1 := integral_sub (i0.const_mul (x ^ 2)) (i1.const_mul (2 * x))
    have s2 := integral_add ((i0.const_mul (x ^ 2)).sub (i1.const_mul (2 * x))) i2
    simp only [Pi.sub_apply] at s2
    rw [s1, integral_const_mul, integral_const_mul] at s2
    refine Eq.trans (integral_congr_ae (Eventually.of_forall fun y => ?_)) s2
    simp only; ring
  rw [e1, e2] at key eq
  set P := moment φ (G ∩ Iio x) 0
  set A := moment φ (G ∩ Iio x) 1
  set B := moment φ (G ∩ Iio x) 2
  refine ⟨exp (φ x) / P ^ 3 * (2 * (x * P - A) ^ 2 - (x ^ 2 * P - 2 * x * A + B) * P), ?_, ?_, fun h0 => eq ?_⟩
  · refine ((d2.div d0 pos.ne').sub ((d1.div d0 pos.ne').pow 2)).congr_deriv ?_
    change (x ^ 2 * exp (φ x) * P - B * (x ^ 0 * exp (φ x))) / P ^ 2 - ((2 : ℕ) : ℝ) * (A / P) ^ (2 - 1) * ((x ^ 1 * exp (φ x) * P - A * (x ^ 0 * exp (φ x))) / P ^ 2) = _
    rw [show 2 - 1 = 1 from rfl, pow_one, pow_zero, pow_one]
    push_cast; field_simp; ring
  · exact mul_nonneg (by positivity) (by linarith)
  · have := (mul_eq_zero.mp h0).resolve_left (by positivity)
    linarith

/-- The moments of the parts tend to those of the whole. -/
lemma moment_tends (h : Density G φ) (k : ℕ) : Tendsto (fun x : G => moment φ (G ∩ Iio (x:ℝ)) k) atTop (𝓝 (moment φ G k)) := by
  set F := G.indicator fun y => y ^ k * exp (φ y) with hF
  have iF : Integrable F := (integrable_indicator_iff h.op.measurableSet).2 (h.moments k)
  have a : ∀ x : ℝ, moment φ (G ∩ Iio x) k = ∫ y, (Iio x).indicator F y := fun x => by
    rw [integral_indicator measurableSet_Iio, hF, setIntegral_indicator h.op.measurableSet, inter_comm]; rfl
  have b : moment φ G k = ∫ y, F y := by rw [hF, integral_indicator h.op.measurableSet]; rfl
  have : Nonempty G := h.ne.to_subtype
  have : G.OrdConnected := h.oc
  simp only [a, b]
  refine tendsto_integral_filter_of_dominated_convergence (fun y => |F y|) (Eventually.of_forall fun x => (iF.indicator measurableSet_Iio).aestronglyMeasurable)
    (Eventually.of_forall fun x => Eventually.of_forall fun y => ?_) iF.abs (Eventually.of_forall fun y => ?_)
  · by_cases hy : y ∈ Iio (x:ℝ)
    · rw [indicator_of_mem hy]; exact le_rfl
    · rw [indicator_of_notMem hy, norm_zero]; exact abs_nonneg _
  · by_cases hy : y ∈ G
    · obtain ⟨r, hr, hball⟩ := Metric.isOpen_iff.mp h.op y hy
      have hz : y + r / 2 ∈ G := hball (by rw [Metric.mem_ball, Real.dist_eq, add_sub_cancel_left, abs_of_pos (by linarith)]; linarith)
      refine tendsto_const_nhds.congr' ?_
      filter_upwards [eventually_ge_atTop (⟨y + r / 2, hz⟩ : G)] with x hx
      have : y + r / 2 ≤ (x : ℝ) := hx
      exact (indicator_of_mem (show y ∈ Iio (x:ℝ) by simp only [mem_Iio]; linarith) F).symm
    · have z : F y = 0 := indicator_of_notMem hy _
      have : (fun x : G => (Iio (x:ℝ)).indicator F y) = fun _ => 0 := by funext x; simp [indicator, z]
      rw [this, z]; exact tendsto_const_nhds

/-- The upper end moves out. -/
lemma grow_up (h : Density G φ) {q : ℝ} (hq : q ∈ G) : spreadOn φ (G ∩ Iio q) ≤ spreadOn φ G ∧
    (spreadOn φ (G ∩ Iio q) = spreadOn φ G → (∀ y < q, y ∈ G) ∧ ∃ c d, ∀ y ∈ G, φ y = c * y + d) := by
  set V := fun x => spreadOn φ (G ∩ Iio x) with hV
  have mono : MonotoneOn V G := by
    refine monotoneOn_of_deriv_nonneg h.conc.1 (fun x hx => ?_) (fun x hx => ?_) fun x hx => ?_
    · obtain ⟨D, d, -⟩ := spread_slope h hx; exact d.continuousAt.continuousWithinAt
    · rw [h.op.interior_eq] at hx; obtain ⟨D, d, -⟩ := spread_slope h hx; exact d.differentiableAt.differentiableWithinAt
    · rw [h.op.interior_eq] at hx; obtain ⟨D, d, d0, -⟩ := spread_slope h hx; rw [d.deriv]; exact d0
  have : Nonempty G := h.ne.to_subtype
  have pos : 0 < moment φ G 0 := by rw [moment_zero]; exact mass_pos h
  have lim : Tendsto (fun x : G => V x) atTop (𝓝 (spreadOn φ G)) :=
    ((moment_tends h 2).div (moment_tends h 0) pos.ne').sub (((moment_tends h 1).div (moment_tends h 0) pos.ne').pow 2)
  have below : ∀ x ∈ G, V x ≤ spreadOn φ G := fun x hx => ge_of_tendsto lim (by filter_upwards [eventually_ge_atTop (⟨x, hx⟩ : G)] with z hz using mono hx z.2 hz)
  refine ⟨below q hq, fun eq => ?_⟩
  -- then nothing is gained on the way
  have flat : ∀ z ∈ G, q < z → G ∩ Iio z = Iio z ∧ ∃ c d, ∀ y ∈ G ∩ Iio z, φ y = c * y + d := fun z hz hqz => by
    obtain ⟨D, d, -, d0⟩ := spread_slope h hz
    refine d0 (d.unique ((hasDerivAt_const z (spreadOn φ G)).congr_of_eventuallyEq ?_))
    filter_upwards [h.op.mem_nhds hz, lt_mem_nhds hqz] with w hw hqw
    exact le_antisymm (below w hw) (eq ▸ mono hq hw hqw.le)
  obtain ⟨r, hr, hball⟩ := Metric.isOpen_iff.mp h.op q hq
  have hz : q + r / 2 ∈ G := hball (by rw [Metric.mem_ball, Real.dist_eq, add_sub_cancel_left, abs_of_pos (by linarith)]; linarith)
  obtain ⟨w1, c, d, w2⟩ := flat _ hz (by linarith)
  have low : ∀ y < q + r / 2, y ∈ G := fun y hy => (show y ∈ G ∩ Iio (q + r / 2) by rw [w1]; exact hy).1
  refine ⟨fun y hy => low y (by linarith), c, d, fun y hy => ?_⟩
  rcases lt_or_ge y (q + r / 2) with hlt | hge
  · exact w2 y ⟨hy, hlt⟩
  · obtain ⟨s, hs, hball'⟩ := Metric.isOpen_iff.mp h.op y hy
    have hy' : y + s / 2 ∈ G := hball' (by rw [Metric.mem_ball, Real.dist_eq, add_sub_cancel_left, abs_of_pos (by linarith)]; linarith)
    obtain ⟨-, c', d', w3⟩ := flat _ hy' (by linarith)
    have a1 := w2 q ⟨hq, by simp only [mem_Iio]; linarith⟩
    have a2 := w2 (q - 1) ⟨low _ (by linarith), by simp only [mem_Iio]; linarith⟩
    have b1 := w3 q ⟨hq, by simp only [mem_Iio]; linarith⟩
    have b2 := w3 (q - 1) ⟨low _ (by linarith), by simp only [mem_Iio]; linarith⟩
    have hc : c' = c := by linarith
    subst hc
    rw [w3 y ⟨hy, by simp only [mem_Iio]; linarith⟩]; linarith

lemma moment_mirror (hG : MeasurableSet G) (k : ℕ) : moment (fun y => φ (-y)) (-G) k = (-1) ^ k * moment φ G k := by
  unfold moment
  rw [← integral_const_mul, ← integral_indicator hG.neg, ← integral_indicator hG, ← integral_neg_eq_self]
  refine integral_congr_ae (Eventually.of_forall fun y => ?_)
  by_cases hy : y ∈ G
  · simp only [indicator, Set.mem_neg, neg_neg, hy, ite_true]; rw [neg_pow]; ring
  · simp [indicator, hy]

lemma spread_mirror (hG : MeasurableSet G) : spreadOn (fun y => φ (-y)) (-G) = spreadOn φ G := by
  unfold spreadOn; rw [moment_mirror hG, moment_mirror hG, moment_mirror hG]; ring

/-- The lower end moves out. -/
lemma grow_down (h : Density G φ) {p : ℝ} (hp : p ∈ G) : spreadOn φ (G ∩ Ioi p) ≤ spreadOn φ G ∧
    (spreadOn φ (G ∩ Ioi p) = spreadOn φ G → (∀ y > p, y ∈ G) ∧ ∃ c d, ∀ y ∈ G, φ y = c * y + d) := by
  have g := grow_up h.mirror (q := -p) (by simpa using hp)
  have e : -G ∩ Iio (-p) = -(G ∩ Ioi p) := by ext y; simp
  rw [e, spread_mirror (h.op.inter isOpen_Ioi).measurableSet, spread_mirror h.op.measurableSet] at g
  refine ⟨g.1, fun eq => ?_⟩
  obtain ⟨g1, c, d, g2⟩ := g.2 eq
  refine ⟨fun y hy => by simpa using g1 (-y) (by linarith), -c, d, fun y hy => ?_⟩
  have := g2 (-y) (by simpa using hy)
  rw [neg_neg] at this; rw [this]; ring

/-- **Lemma 1** of counting_peaks.rst. Let `U` have a log-concave density on an open interval `J`, and let `E` be a stretch of `J` and `F` one that holds `E`. The variance of `U`, given that it is in the stretch, is at `F` at
least what it is at `E`, and more, unless the law is exponential on `F` and `E` runs on without an end on one side, so that only the other end moves. -/
theorem spread_grows {J : Set ℝ} (h : Density J φ) {E F : Set ℝ} (hE : IsOpen E) (cE : E.OrdConnected) (nE : E.Nonempty) (hF : IsOpen F) (cF : F.OrdConnected) (hEF : E ⊆ F) (hFJ : F ⊆ J) :
    spreadOn φ E ≤ spreadOn φ F ∧ (E ≠ F → ¬((∃ c d, ∀ y ∈ F, φ y = c * y + d) ∧ ((∃ q, E = Iio q) ∨ ∃ p, E = Ioi p)) → spreadOn φ E < spreadOn φ F) := by
  have dF := h.mono hF cF (nE.mono hEF) hFJ
  -- first the lower end
  obtain ⟨M, hM, cM, hEM, hMF, below, stepM⟩ : ∃ M, IsOpen M ∧ M.OrdConnected ∧ E ⊆ M ∧ M ⊆ F ∧ (∀ x ∈ M, ∃ e ∈ E, e ≤ x) ∧ (M = F ∨ ∃ p ∈ F, M = F ∩ Ioi p) := by
    by_cases hp : ∃ p ∈ F, ∀ e ∈ E, p < e
    · obtain ⟨p, pF, hp⟩ := hp
      have bd : BddBelow E := ⟨p, fun e he => (hp e he).le⟩
      obtain ⟨e₀, he₀⟩ := nE
      have mem : sInf E ∈ F := cF.out pF (hEF he₀) ⟨le_csInf ⟨e₀, he₀⟩ fun e he => (hp e he).le, csInf_le bd he₀⟩
      refine ⟨F ∩ Ioi (sInf E), hF.inter isOpen_Ioi, cF.inter ordConnected_Ioi, fun e he => ⟨hEF he, ?_⟩, inter_subset_left, fun x hx => ?_, Or.inr ⟨_, mem, rfl⟩⟩
      · obtain ⟨r, hr, hball⟩ := Metric.isOpen_iff.mp hE e he
        have := csInf_le bd (hball (show e - r / 2 ∈ _ by rw [Metric.mem_ball, Real.dist_eq, sub_sub_cancel_left, abs_neg, abs_of_pos (by linarith)]; linarith))
        simp only [mem_Ioi]; linarith
      · obtain ⟨e, he, hlt⟩ := exists_lt_of_csInf_lt ⟨e₀, he₀⟩ hx.2
        exact ⟨e, he, hlt.le⟩
    · push Not at hp
      exact ⟨F, hF, cF, hEF, Subset.rfl, hp, Or.inl rfl⟩
  have dM := h.mono hM cM (nE.mono hEM) (hMF.trans hFJ)
  -- then the upper one
  have stepE : E = M ∨ ∃ q ∈ M, E = M ∩ Iio q := by
    by_cases hu : ∃ u ∈ M, ∀ e ∈ E, e < u
    · obtain ⟨u, uM, hu⟩ := hu
      have bd : BddAbove E := ⟨u, fun e he => (hu e he).le⟩
      obtain ⟨e₀, he₀⟩ := nE
      refine Or.inr ⟨sSup E, cM.out (hEM he₀) uM ⟨le_csSup bd he₀, csSup_le ⟨e₀, he₀⟩ fun e he => (hu e he).le⟩, Subset.antisymm (fun e he => ⟨hEM he, ?_⟩) fun x hx => ?_⟩
      · obtain ⟨r, hr, hball⟩ := Metric.isOpen_iff.mp hE e he
        have := le_csSup bd (hball (show e + r / 2 ∈ _ by rw [Metric.mem_ball, Real.dist_eq, add_sub_cancel_left, abs_of_pos (by linarith)]; linarith))
        simp only [mem_Iio]; linarith
      · obtain ⟨e, he, hlt⟩ := exists_lt_of_lt_csSup ⟨e₀, he₀⟩ hx.2
        obtain ⟨e', he', hle⟩ := below x hx.1
        exact cE.out he' he ⟨hle, hlt.le⟩
    · push Not at hu
      refine Or.inl (Subset.antisymm hEM fun x hx => ?_)
      obtain ⟨e, he, hle⟩ := hu x hx
      obtain ⟨e', he', hle'⟩ := below x hx
      exact cE.out he' he ⟨hle', hle⟩
  have s1 : spreadOn φ E ≤ spreadOn φ M := by
    rcases stepE with e | ⟨q, hq, e⟩
    · rw [e]
    · rw [e]; exact (grow_up dM hq).1
  have s2 : spreadOn φ M ≤ spreadOn φ F := by
    rcases stepM with e | ⟨p, hp, e⟩
    · rw [e]
    · rw [e]; exact (grow_down dF hp).1
  refine ⟨s1.trans s2, fun ne no => lt_of_le_of_ne (s1.trans s2) fun eq => no ?_⟩
  have e1 : spreadOn φ E = spreadOn φ M := le_antisymm s1 (by rw [eq]; exact s2)
  have e2 : spreadOn φ M = spreadOn φ F := e1.symm.trans eq
  rcases stepE with e | ⟨q, hq, e⟩
  · rcases stepM with e' | ⟨p, hp, e'⟩
    · exact absurd (e.trans e') ne
    · rw [e'] at e2
      obtain ⟨g1, g2⟩ := (grow_down dF hp).2 e2
      exact ⟨g2, Or.inr ⟨p, by rw [e, e']; exact Subset.antisymm inter_subset_right fun y hy => ⟨g1 y hy, hy⟩⟩⟩
  · rw [e] at e1
    obtain ⟨g1, g2⟩ := (grow_up dM hq).2 e1
    have eq' : E = Iio q := by rw [e]; exact Subset.antisymm inter_subset_right fun y hy => ⟨g1 y hy, hy⟩
    rcases stepM with e' | ⟨p, hp, e'⟩
    · exact ⟨e' ▸ g2, Or.inl ⟨q, eq'⟩⟩
    · have := g1 (min p q - 1) (by linarith [min_le_right p q])
      rw [e'] at this
      have := this.2
      simp only [mem_Ioi] at this
      linarith [min_le_left p q]

end Surpyval.CountingPeaksVariance

#print axioms Surpyval.CountingPeaksVariance.spread_grows
