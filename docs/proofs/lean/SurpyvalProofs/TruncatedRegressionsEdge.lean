import SurpyvalProofs.TruncatedRegressionsHeld

/-!
# The normal law's integral at the edge `q = 0`

For Theorem 11 (b) of `docs/proofs/truncated_regressions.rst`. At `q = 0` the density in a window is `e^(-μ v)`. Here: the integral of the page grows without limit towards a law at the edge that
has none (`whole_low`), and where it has one it has a slope inwards, linear in the direction, by the means of `v` and `v²/2` (`edge_slope`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedRegressions

variable {A B : EReal}

/-! ## The integral over a bounded part of the ages -/

/-- The integral over the ages between `-n` and `n`. -/
noncomputable def partOf (A B : EReal) (n : ℕ) (θ : ℝ × ℝ) : ℝ := ∫ v in Ioo (-(n : ℝ)) n, exp (expo θ v) ∂(volume.restrict (ages A B))

lemma partOf_fin (A B : EReal) (n : ℕ) (θ : ℝ × ℝ) : IntegrableOn (fun v => exp (expo θ v)) (Ioo (-(n : ℝ)) n) (volume.restrict (ages A B)) := by
  have : IntegrableOn (fun v => exp (expo θ v)) (Ioo (-(n : ℝ)) n) :=
    ((continuous_exp.comp (expo_continuous θ)).continuousOn.integrableOn_compact (isCompact_Icc (a := -(n : ℝ)) (b := n))).mono_set Ioo_subset_Icc_self
  exact this.mono_measure Measure.restrict_le_self

lemma partOf_continuous (A B : EReal) (n : ℕ) : Continuous (partOf A B n) := by
  refine continuous_iff_continuousAt.2 fun θ => ?_
  let C := exp ((‖θ‖ + 1) * ((n : ℝ) ^ 2 + n))
  have : IsFiniteMeasure ((volume.restrict (ages A B)).restrict (Ioo (-(n : ℝ)) n)) := ⟨by
    rw [Measure.restrict_apply_univ]
    exact (Measure.restrict_apply_le _ _).trans_lt (by rw [Real.volume_Ioo]; exact ENNReal.ofReal_lt_top)⟩
  refine continuousAt_of_dominated (bound := fun _ => C) (Eventually.of_forall fun x => (continuous_exp.comp (expo_continuous x)).aestronglyMeasurable) ?_ (integrable_const C) ?_
  · filter_upwards [Metric.ball_mem_nhds θ one_pos] with x hx
    refine (ae_restrict_mem measurableSet_Ioo).mono fun v hv => ?_
    rw [Real.norm_of_nonneg (exp_pos _).le]
    refine exp_le_exp.2 ?_
    have nx : ‖x‖ ≤ ‖θ‖ + 1 := by
      have := norm_le_norm_add_norm_sub' x θ
      have h2 : ‖x - θ‖ < 1 := by rwa [← dist_eq_norm]
      linarith
    have h1 : |x.1| ≤ ‖θ‖ + 1 := (norm_fst_le x).trans nx
    have h2 : |x.2| ≤ ‖θ‖ + 1 := (norm_snd_le x).trans nx
    have hv1 : |v| ≤ n := abs_le.2 ⟨hv.1.le, hv.2.le⟩
    have n0 : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    have a1 : |x.1 * v| ≤ (‖θ‖ + 1) * n := by rw [abs_mul]; exact mul_le_mul h1 hv1 (abs_nonneg _) (by positivity)
    have a2 : |x.2 * v ^ 2| ≤ (‖θ‖ + 1) * (n : ℝ) ^ 2 := by
      rw [abs_mul, abs_pow]; exact mul_le_mul h2 (pow_le_pow_left₀ (abs_nonneg _) hv1 2) (by positivity) (by positivity)
    have b1 := neg_abs_le (x.1 * v)
    have b2 := neg_abs_le (x.2 * v ^ 2)
    have : 0 ≤ (‖θ‖ + 1) * (n : ℝ) ^ 2 := by positivity
    simp only [expo]; linarith
  · refine Eventually.of_forall fun v => ?_
    have : Continuous fun x : ℝ × ℝ => exp (expo x v) := by unfold expo; fun_prop
    exact this.continuousAt

lemma ages_cover (A B : EReal) : AECover (volume.restrict (ages A B)) atTop fun n : ℕ => Ioo (-(n : ℝ)) n :=
  aecover_Ioo (tendsto_neg_atTop_atBot.comp tendsto_natCast_atTop_atTop) tendsto_natCast_atTop_atTop

lemma partOf_le (n : ℕ) {θ : ℝ × ℝ} (h : θ ∈ There A B) : partOf A B n θ ≤ whole A B θ :=
  setIntegral_le_integral h (Eventually.of_forall fun _ => (exp_pos _).le)

/-- The parts reach any number below the integral, and any number at all where there is no integral. -/
lemma partOf_reaches {θ : ℝ × ℝ} {Y : ℝ} (hY : θ ∈ There A B → Y < whole A B θ) : ∃ n, Y < partOf A B n θ := by
  by_cases h : θ ∈ There A B
  · exact ((ages_cover A B).integral_tendsto_of_countably_generated h |>.eventually (lt_mem_nhds (hY h))).exists
  · by_contra hn
    push Not at hn
    refine h ((ages_cover A B).integrable_of_integral_norm_bounded Y (fun n => partOf_fin A B n θ) (Eventually.of_forall fun n => ?_))
    refine (le_of_eq ?_).trans (hn n)
    exact integral_congr_ae (Eventually.of_forall fun v => Real.norm_of_nonneg (exp_pos _).le)

/-- **Near a law**: the integral is above any number below that of the law; above any number at all near a law whose integral is infinite. -/
lemma whole_low {θ0 : ℝ × ℝ} {Y : ℝ} (hY : θ0 ∈ There A B → Y < whole A B θ0) : ∀ᶠ θ in 𝓝 θ0, θ ∈ There A B → Y < whole A B θ := by
  obtain ⟨n, hn⟩ := partOf_reaches hY
  filter_upwards [(partOf_continuous A B n).continuousAt.eventually (lt_mem_nhds hn)] with θ h1 h2
  exact h1.trans_le (partOf_le n h2)

/-! ## Laws at the edge -/

/-- Turned round: an integral over ages without a start. -/
lemma integrable_turned {f : ℝ → ℝ} {S : Set ℝ} : IntegrableOn (fun v => f (-v)) (Neg.neg ⁻¹' S) ↔ IntegrableOn f S :=
  (Measure.measurePreserving_neg (volume : Measure ℝ)).integrableOn_comp_preimage (MeasurableEquiv.neg ℝ).measurableEmbedding

/-- **Room at the edge**: a law `e^(-μ v)` with a finite integral on its window still has one when it is multiplied by `e^(ε |v|)`, for some `ε > 0`. -/
lemma edge_room (hAB : A < B) {μ : ℝ} (h : (μ, 0) ∈ There A B) : ∃ ε > 0, IntegrableOn (fun v => exp (-(μ * v) + ε * |v|)) (ages A B) := by
  have e0 : ∀ v, expo (μ, 0) v = -(μ * v) := fun v => by simp [expo]
  have h' : IntegrableOn (fun v => exp (-(μ * v))) (ages A B) := by
    have h2 : IntegrableOn (fun v => exp (expo (μ, 0) v)) (ages A B) := h
    simpa only [e0] using h2
  -- a window that is open above
  have up : ∀ {μ a : ℝ}, IntegrableOn (fun v => exp (-(μ * v))) (Ioi a) → 0 < μ ∧ IntegrableOn (fun v => exp (-(μ * v) + μ / 2 * |v|)) (Ioi a) := by
    intro μ a hi
    have hμ : 0 < μ := by
      by_contra hn
      have c : IntegrableOn (fun _ : ℝ => (1 : ℝ)) (Ioi (max a 0)) := by
        refine Integrable.mono' (hi.mono_set (Ioi_subset_Ioi (le_max_left a 0))) aestronglyMeasurable_const ((ae_restrict_mem measurableSet_Ioi).mono fun v hv => ?_)
        rw [norm_one]
        have : 0 ≤ v := (le_max_right a 0).trans (mem_Ioi.1 hv).le
        exact one_le_exp (by nlinarith [not_lt.1 hn])
      rw [integrableOn_const_iff (by simp)] at c
      simp at c
    refine ⟨hμ, ?_⟩
    have g := (integrableOn_exp_mul_Ioi (show -(μ / 2) < 0 by linarith) a).const_mul (exp (μ * |a|))
    refine Integrable.mono' g (by fun_prop : Continuous fun v : ℝ => exp (-(μ * v) + μ / 2 * |v|)).aestronglyMeasurable ((ae_restrict_mem measurableSet_Ioi).mono fun v hv => ?_)
    rw [Real.norm_of_nonneg (exp_pos _).le, ← exp_add]
    refine exp_le_exp.2 ?_
    have : |v| ≤ v + 2 * |a| := by
      rcases le_total 0 v with h | h
      · rw [abs_of_nonneg h]; linarith [abs_nonneg a]
      · rw [abs_of_nonpos h]; have := neg_abs_le a; have := mem_Ioi.1 hv; linarith
    nlinarith
  have eIoi : ∀ a : ℝ, ages a ⊤ = Ioi a := fun a => by ext v; simp [ages]
  induction A with
  | top => exact absurd hAB (not_lt.2 le_top)
  | coe a => induction B with
    | bot => exact absurd hAB (not_lt.2 bot_le)
    | top =>
      rw [eIoi] at h' ⊢
      exact ⟨μ / 2, half_pos (up h').1, (up h').2⟩
    | coe b =>
      refine ⟨1, one_pos, ?_⟩
      have e : ages a b ⊆ Icc a b := fun v hv => ⟨(EReal.coe_lt_coe_iff.1 hv.1).le, (EReal.coe_lt_coe_iff.1 hv.2).le⟩
      exact ((by fun_prop : Continuous fun v : ℝ => exp (-(μ * v) + 1 * |v|)).continuousOn.integrableOn_compact isCompact_Icc).mono_set e
  | bot => induction B with
    | bot => exact absurd hAB (lt_irrefl _)
    | top =>
      -- no law is finite on all ages
      exfalso
      have e : ages ⊥ ⊤ = univ := by ext v; simp [ages]
      rw [e] at h'
      have a1 := (up (h'.mono_set (subset_univ (Ioi 0)))).1
      have a2 : IntegrableOn (fun v => exp (-(-μ * v))) (Ioi (0 : ℝ)) := by
        have := (integrable_turned (f := fun v => exp (-(μ * v))) (S := univ)).2 h'
        refine (this.mono_set (subset_univ _)).congr (Eventually.of_forall fun v => ?_)
        simp only; ring_nf
      linarith [(up a2).1]
    | coe b =>
      have e : ages ⊥ b = Neg.neg ⁻¹' (Ioi (-b)) := by ext v; simp [ages]
      rw [e] at h' ⊢
      have a : IntegrableOn (fun v => exp (-(-μ * v))) (Ioi (-b)) := by
        refine (integrable_turned (f := fun v => exp (-(-μ * v)))).1 (h'.congr (Eventually.of_forall fun v => ?_))
        simp only; ring_nf
      obtain ⟨p, i⟩ := up a
      refine ⟨-μ / 2, by linarith, ((integrable_turned (f := fun v => exp (-(-μ * v) + -μ / 2 * |v|))).2 i).congr (Eventually.of_forall fun v => ?_)⟩
      simp only [abs_neg]; ring_nf

/-- The bound that all that follows rests on: along a direction `(a, c)`, `c ≥ 0`, from the edge, for small `t ≥ 0`. -/
lemma edge_bound {μ ε : ℝ} (hε : 0 < ε) (a : ℝ) {c : ℝ} (hc : 0 ≤ c) {t : ℝ} (h0 : 0 ≤ t) (h1 : t * |a| ≤ ε / 2) (v : ℝ) :
    exp (expo ((μ, 0) + t • (a, c)) v) ≤ exp (-(μ * v) + ε / 2 * |v|) ∧
      (1 + |v| + v ^ 2) * exp (expo ((μ, 0) + t • (a, c)) v) ≤ (1 + 2 / ε + 8 / ε ^ 2) * exp (-(μ * v) + ε * |v|) := by
  have m : exp (expo ((μ, 0) + t • (a, c)) v) ≤ exp (-(μ * v) + ε / 2 * |v|) := by
    refine exp_le_exp.2 ?_
    simp only [expo, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul, zero_add]
    have k1 : -(t * a * v) ≤ ε / 2 * |v| := by
      refine (neg_le_abs _).trans ?_
      rw [abs_mul, abs_mul, abs_of_nonneg h0]; exact mul_le_mul_of_nonneg_right h1 (abs_nonneg v)
    have k2 : 0 ≤ t * c * v ^ 2 := by positivity
    linarith
  refine ⟨m, ?_⟩
  -- `1 + x + x² ≤ C e^(ε x / 2)`
  have x0 := abs_nonneg v
  have k : 1 + |v| + v ^ 2 ≤ (1 + 2 / ε + 8 / ε ^ 2) * exp (ε / 2 * |v|) := by
    have e1 := quadratic_le_exp_of_nonneg (show 0 ≤ ε / 2 * |v| by positivity)
    have a1 : |v| ≤ 2 / ε * exp (ε / 2 * |v|) := by
      have : ε / 2 * |v| ≤ exp (ε / 2 * |v|) := by nlinarith [sq_nonneg (ε / 2 * |v|)]
      calc |v| = 2 / ε * (ε / 2 * |v|) := by field_simp
        _ ≤ _ := mul_le_mul_of_nonneg_left this (by positivity)
    have a2 : v ^ 2 ≤ 8 / ε ^ 2 * exp (ε / 2 * |v|) := by
      have : (ε / 2 * |v|) ^ 2 / 2 ≤ exp (ε / 2 * |v|) := by
        have : 0 ≤ ε / 2 * |v| := by positivity
        linarith
      calc v ^ 2 = 8 / ε ^ 2 * ((ε / 2 * |v|) ^ 2 / 2) := by rw [mul_pow, sq_abs]; field_simp; ring
        _ ≤ _ := mul_le_mul_of_nonneg_left this (by positivity)
    have a3 : 1 ≤ exp (ε / 2 * |v|) := one_le_exp (by positivity)
    linarith
  calc (1 + |v| + v ^ 2) * exp (expo ((μ, 0) + t • (a, c)) v) ≤ (1 + 2 / ε + 8 / ε ^ 2) * exp (ε / 2 * |v|) * exp (-(μ * v) + ε / 2 * |v|) :=
        mul_le_mul k m (exp_pos _).le (by positivity)
    _ = _ := by rw [mul_assoc, ← exp_add]; ring_nf

/-- The way inwards from a law at the edge stays where the integral is finite, for a while. -/
lemma edge_there {μ ε : ℝ} (hε : 0 < ε) (hi : IntegrableOn (fun v => exp (-(μ * v) + ε * |v|)) (ages A B)) (a : ℝ) {c : ℝ} (hc : 0 ≤ c) {t : ℝ} (h0 : 0 ≤ t) (h1 : t * |a| ≤ ε / 2) :
    (μ, 0) + t • (a, c) ∈ There A B := by
  refine Integrable.mono' hi (continuous_exp.comp (expo_continuous _)).aestronglyMeasurable (Eventually.of_forall fun v => ?_)
  rw [Real.norm_of_nonneg (exp_pos _).le]
  refine (edge_bound (μ := μ) hε a hc h0 h1 v).1.trans (exp_le_exp.2 ?_)
  have := mul_nonneg hε.le (abs_nonneg v); linarith

/-- **The slope at the edge.** From a law at the edge with a finite integral, along `(a, c)` with `c ≥ 0`, `I_AB` has the slope `-(a m₁ + c m₂)`, with the means `m₁` of `v` and `m₂` of `v²/2` under
that law. -/
theorem edge_slope (hAB : A < B) {μ : ℝ} (h : (μ, 0) ∈ There A B) (a : ℝ) {c : ℝ} (hc : 0 ≤ c) :
    HasDerivWithinAt (fun t : ℝ => logWhole A B ((μ, 0) + t • (a, c))) (-(a * meanV A B (μ, 0) + c * meanSq A B (μ, 0))) (Ici 0) 0 := by
  obtain ⟨ε, hε, hi⟩ := edge_room hAB h
  set K := 1 + 2 / ε + 8 / ε ^ 2 with hK
  have K0 : 0 < K := by positivity
  set δ := ε / (2 * (|a| + 1)) with hδ
  have δ0 : 0 < δ := by positivity
  have small : ∀ t, t ∈ Icc 0 δ → t * |a| ≤ ε / 2 := fun t ht => by
    have a0 := abs_nonneg a
    calc t * |a| ≤ δ * (|a| + 1) := mul_le_mul ht.2 (by linarith) a0 δ0.le
      _ = ε / 2 := by rw [hδ]; field_simp
  set E : ℝ → ℝ → ℝ := fun t v => exp (expo ((μ, 0) + t • (a, c)) v) with hE
  have Ec : ∀ t, Continuous (E t) := fun t => continuous_exp.comp (expo_continuous _)
  have Et : ∀ v, Continuous fun t => E t v := fun v => by
    have : (fun t => E t v) = fun t => exp (expo (μ, 0) v + t * expo (a, c) v) := funext fun t => by simp only [hE]; rw [expo_line]
    rw [this]; fun_prop
  -- integrals of `φ e^(...)` with `|φ| ≤ C (1 + |v| + v²)` are continuous at 0 from the right
  have ct : ∀ (φ : ℝ → ℝ) (C : ℝ), Continuous φ → 0 ≤ C → (∀ v, |φ v| ≤ C * (1 + |v| + v ^ 2)) →
      ContinuousWithinAt (fun t => ∫ v in ages A B, φ v * E t v) (Ici 0) 0 ∧ ∀ t ∈ Icc 0 δ, IntegrableOn (fun v => φ v * E t v) (ages A B) := by
    intro φ C hφ hC hb
    have dom : ∀ t ∈ Icc 0 δ, ∀ v, ‖φ v * E t v‖ ≤ C * K * exp (-(μ * v) + ε * |v|) := fun t ht v => by
      rw [Real.norm_eq_abs, abs_mul, abs_of_pos (exp_pos _)]
      have b1 := (edge_bound (μ := μ) hε a hc ht.1 (small t ht) v).2
      calc |φ v| * E t v ≤ C * (1 + |v| + v ^ 2) * E t v := mul_le_mul_of_nonneg_right (hb v) (exp_pos _).le
        _ = C * ((1 + |v| + v ^ 2) * E t v) := by ring
        _ ≤ C * (K * exp (-(μ * v) + ε * |v|)) := mul_le_mul_of_nonneg_left b1 hC
        _ = _ := by ring
    refine ⟨continuousWithinAt_of_dominated (bound := fun v => C * K * exp (-(μ * v) + ε * |v|)) (Eventually.of_forall fun t => (hφ.mul (Ec t)).aestronglyMeasurable) ?_ (hi.const_mul _)
      (Eventually.of_forall fun v => (continuous_const.mul (Et v)).continuousWithinAt), fun t ht => Integrable.mono' (hi.const_mul (C * K)) (hφ.mul (Ec t)).aestronglyMeasurable
        (Eventually.of_forall (dom t ht))⟩
    filter_upwards [Icc_mem_nhdsGE δ0] with t ht using Eventually.of_forall (dom t ht)
  have b1 : ∀ v : ℝ, |(1 : ℝ)| ≤ 1 * (1 + |v| + v ^ 2) := fun v => by rw [abs_one]; nlinarith [abs_nonneg v, sq_nonneg v]
  have b2 : ∀ v : ℝ, |expo (a, c) v| ≤ (|a| + c) * (1 + |v| + v ^ 2) := fun v => by
    simp only [expo]
    rw [abs_neg]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul a v, abs_of_nonneg (show 0 ≤ c * v ^ 2 / 2 by positivity)]
    have := abs_nonneg a; have := abs_nonneg v
    nlinarith [mul_nonneg (abs_nonneg a) (abs_nonneg v), mul_nonneg hc (abs_nonneg v), mul_nonneg hc (sq_nonneg v), mul_nonneg (abs_nonneg a) (sq_nonneg v)]
  have cc : Continuous (expo (a, c)) := expo_continuous _
  obtain ⟨c1, i1⟩ := ct (fun _ => 1) 1 continuous_const zero_le_one b1
  obtain ⟨c2, i2⟩ := ct (expo (a, c)) (|a| + c) cc (by positivity) b2
  simp only [one_mul] at c1 i1
  -- the slope of the integral inside
  have d : ∀ t ∈ Ioo 0 δ, HasDerivAt (fun t => ∫ v in ages A B, E t v) (∫ v in ages A B, expo (a, c) v * E t v) t := by
    intro t ht
    refine (hasDerivAt_integral_of_dominated_loc_of_deriv_le (F := fun t v => E t v) (F' := fun t v => expo (a, c) v * E t v) (bound := fun v => (|a| + c) * K * exp (-(μ * v) + ε * |v|))
      (Ioo_mem_nhds ht.1 ht.2) (Eventually.of_forall fun t => (Ec t).aestronglyMeasurable) (i1 t ⟨ht.1.le, ht.2.le⟩) (cc.mul (Ec t)).aestronglyMeasurable
      (Eventually.of_forall fun v s hs => ?_) (hi.const_mul _) (Eventually.of_forall fun v s _ => ?_)).2
    · rw [Real.norm_eq_abs, abs_mul, abs_of_pos (exp_pos _)]
      have e1 := (edge_bound (μ := μ) hε a hc hs.1.le (small s ⟨hs.1.le, hs.2.le⟩) v).2
      calc |expo (a, c) v| * E s v ≤ (|a| + c) * (1 + |v| + v ^ 2) * E s v := mul_le_mul_of_nonneg_right (b2 v) (exp_pos _).le
        _ = (|a| + c) * ((1 + |v| + v ^ 2) * E s v) := by ring
        _ ≤ (|a| + c) * (K * exp (-(μ * v) + ε * |v|)) := mul_le_mul_of_nonneg_left e1 (by positivity)
        _ = _ := by ring
    · have e : (fun t => E t v) = fun t => exp (expo (μ, 0) v + t * expo (a, c) v) := funext fun t => by simp only [hE]; rw [expo_line]
      have := (((hasDerivAt_id s).mul_const (expo (a, c) v)).const_add (expo (μ, 0) v)).exp
      rw [e]; refine this.congr_deriv ?_
      simp only [id, hE]; rw [expo_line]; ring
  have dw : HasDerivWithinAt (fun t => ∫ v in ages A B, E t v) (∫ v in ages A B, expo (a, c) v * E 0 v) (Ici 0) 0 := by
    refine hasDerivWithinAt_Ici_of_tendsto_deriv (s := Ioo 0 δ) (fun t ht => (d t ht).differentiableAt.differentiableWithinAt) (c1.mono fun t ht => ht.1.le) (Ioo_mem_nhdsGT δ0) ?_
    refine (c2.mono (Ioi_subset_Ici le_rfl)).congr' ?_
    filter_upwards [Ioo_mem_nhdsGT δ0] with t ht using (d t ht).deriv.symm
  have E0 : ∀ v, E 0 v = exp (expo (μ, 0) v) := fun v => by simp only [hE, zero_smul, add_zero]
  have W : 0 < ∫ v in ages A B, E 0 v := by simp only [E0]; exact whole_there hAB h
  have l := dw.log W.ne'
  refine l.congr_deriv ?_
  -- the two means
  have j1 : IntegrableOn (fun v => v * exp (expo (μ, 0) v)) (ages A B) := by
    simpa only [E0] using (ct (fun v => v) 1 continuous_id zero_le_one fun v => by nlinarith [abs_nonneg v, sq_nonneg v]).2 0 ⟨le_rfl, δ0.le⟩
  have j2 : IntegrableOn (fun v => v ^ 2 / 2 * exp (expo (μ, 0) v)) (ages A B) := by
    simpa only [E0] using (ct (fun v => v ^ 2 / 2) 1 (by fun_prop) zero_le_one fun v => by
      rw [abs_of_nonneg (by positivity)]; nlinarith [abs_nonneg v, sq_nonneg v]).2 0 ⟨le_rfl, δ0.le⟩
  have e : ∫ v in ages A B, expo (a, c) v * E 0 v = -a * (∫ v in ages A B, v * exp (expo (μ, 0) v)) + -c * ∫ v in ages A B, v ^ 2 / 2 * exp (expo (μ, 0) v) := by
    rw [← integral_const_mul, ← integral_const_mul, ← integral_add (j1.const_mul _) (j2.const_mul _)]
    refine integral_congr_ae (Eventually.of_forall fun v => ?_)
    simp only [E0]; simp only [expo]; ring
  have w : ∫ v in ages A B, E 0 v = whole A B (μ, 0) := by simp only [E0]; rfl
  have W' : whole A B (μ, 0) ≠ 0 := w ▸ W.ne'
  rw [e, w, meanV, meanSq]; field_simp; ring

#print axioms whole_low
#print axioms edge_room
#print axioms edge_slope

end Surpyval.TruncatedRegressions
