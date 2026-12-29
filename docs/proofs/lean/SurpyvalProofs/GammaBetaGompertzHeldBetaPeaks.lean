import SurpyvalProofs.GammaBetaGompertzHeldTilt

/-!
# One parameter held: one peak, for the Beta

Theorem 7a of `docs/proofs/gamma_beta_gompertz.rst` for a Beta with a shape held at 1 or more, any rows without late entry.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzHeld

open GammaDirectLaw GammaBetaGompertzSharper GammaBetaGompertzOneAge GammaBetaGompertzBetaLaw GammaBetaGompertzBetaOneAge GammaBetaGompertzBetaBest

variable {rows : List Row} {a b k x : ℝ}

/-- `m` for the Beta: `(1 - e^y)^{b - 1}` below 0. -/
noncomputable def betaBase (b : ℝ) : ℝ → ℝ := (Iio (0 : ℝ)).indicator fun y => (1 - exp y) ^ (b - 1)

lemma betaBase_in {y : ℝ} (hy : y < 0) : 0 < 1 - exp y ∧ betaBase b y = (1 - exp y) ^ (b - 1) :=
  ⟨by linarith [exp_lt_one_iff.2 hy], indicator_of_mem (mem_Iio.2 hy) _⟩

lemma beta_change (hk : 0 < k) (hb : 0 < b) (u : ℝ) : exp u / 1 * betaDens k b (exp u / 1) = tilt (betaBase b) k u / ProbabilityTheory.beta k b := by
  rw [div_one]
  by_cases hu : u < 0
  · obtain ⟨p, e⟩ := betaBase_in (b := b) hu
    have hx : exp u ∈ Ioo (0 : ℝ) 1 := ⟨exp_pos u, exp_lt_one_iff.2 hu⟩
    unfold tilt
    rw [e, show betaDens k b (exp u) = _ from dens_inside (v := (k, b)) ⟨hk, hb⟩ hx, rpow_def_of_pos p, ← exp_add, mul_div_assoc', ← exp_add]
    congr 2; unfold ages; rw [log_exp]; ring
  · have e : betaBase b u = 0 := indicator_of_notMem hu _
    have : exp u ∉ Ioo (0 : ℝ) 1 := fun h => hu (exp_lt_one_iff.1 h.2)
    unfold tilt; rw [e, dens_outside this]; simp

lemma beta_base (hb : 1 ≤ b) : Base (betaBase b) (Iio 0) where
  isOpen := isOpen_Iio
  conn := ordConnected_Iio
  pos := fun y hy => by obtain ⟨p, e⟩ := betaBase_in (b := b) hy; rw [e]; exact rpow_pos_of_pos p _
  out := fun y hy => indicator_of_notMem hy _
  cont := by
    refine ContinuousOn.congr (f := fun y => (1 - exp y) ^ (b - 1)) ?_ fun y hy => (betaBase_in hy).2
    exact ContinuousOn.rpow_const (by fun_prop) fun y hy => Or.inl (betaBase_in (b := b) hy).1.ne'
  meas := Measurable.indicator (by fun_prop) measurableSet_Iio
  crossed := fun y e w hy hw => by
    have nn : ∀ z, 0 ≤ betaBase b z := fun z => by
      by_cases hz : z < 0
      · obtain ⟨p, e⟩ := betaBase_in (b := b) hz; rw [e]; exact (rpow_pos_of_pos p _).le
      · exact (indicator_of_notMem hz _).ge
    by_cases he : e < 0
    · obtain ⟨p1, e1⟩ := betaBase_in (b := b) he
      obtain ⟨p2, e2⟩ := betaBase_in (b := b) (by linarith : y - w < 0)
      obtain ⟨p3, e3⟩ := betaBase_in (b := b) (by linarith : y < 0)
      obtain ⟨p4, e4⟩ := betaBase_in (b := b) (by linarith : e - w < 0)
      rw [e1, e2, e3, e4, ← mul_rpow p1.le p2.le, ← mul_rpow p3.le p4.le]
      refine rpow_le_rpow (mul_pos p1 p2).le ?_ (by linarith)
      have a : exp y ≤ exp e := exp_le_exp.2 hy
      have c : exp (-w) ≤ 1 := exp_le_one_iff.2 (by linarith)
      have f1 : exp (y - w) = exp y * exp (-w) := by rw [← exp_add]; rfl
      have f2 : exp (e - w) = exp e * exp (-w) := by rw [← exp_add]; rfl
      rw [f1, f2]; nlinarith
    · rw [show betaBase b e = 0 from indicator_of_notMem he _, zero_mul]; exact mul_nonneg (nn _) (nn _)
  int := fun k hk => by
    have b0 : 0 < b := by linarith
    have h := (exp_change (f := betaDens k b) one_pos (beta_change hk b0) univ MeasurableSet.univ).1
    rw [image_whole one_pos, integrableOn_univ] at h
    have B0 := (beta_eq (v := (k, b)) ⟨hk, b0⟩).1
    have := (h.1 (beta_integrable (v := (k, b)) ⟨hk, b0⟩).1.integrableOn).mul_const (ProbabilityTheory.beta k b)
    exact this.congr (Eventually.of_forall fun u => div_mul_cancel₀ _ B0.ne')

lemma beta_whole (hk : 0 < k) (hb : 0 < b) : ∫ z, tilt (betaBase b) k z = ProbabilityTheory.beta k b := by
  have B0 := (beta_eq (v := (k, b)) ⟨hk, hb⟩).1
  have h := (exp_change (f := betaDens k b) one_pos (beta_change hk hb) univ MeasurableSet.univ).2
  rw [image_whole one_pos, setIntegral_univ, integral_div] at h
  have t : ∫ x in Ioi 0, betaDens k b x = 1 := surv_one hk hb
  rw [t, eq_div_iff B0.ne'] at h; simp only at h; linarith

lemma beta_outlives (hk : 0 < k) (hb : 0 < b) (hx : 0 < x) : betaSurv k b x = (∫ z in Ioi (log x), tilt (betaBase b) k z) / ∫ z, tilt (betaBase b) k z := by
  have h := (exp_change (f := betaDens k b) one_pos (beta_change hk hb) (Ioi (log (1 * x))) measurableSet_Ioi).2
  rw [image_above one_pos hx, integral_div, one_mul] at h
  rw [beta_whole hk hb]; exact h

lemma beta_point (hk : 0 < k) (hb : 0 < b) (hx : 0 < x) : betaDens k b x = x⁻¹ * (tilt (betaBase b) k (log x) / ∫ z, tilt (betaBase b) k z) := by
  have h := beta_change hk hb (log x)
  rw [div_one, exp_log hx] at h
  rw [beta_whole hk hb, ← h]; field_simp

/-- The Beta with its second shape held, in `y = log x`. -/
lemma beta_first_tilts (hb : 1 ≤ b) : Tilts (betaBase b) (Iio 0) (Ioo 0 1) (fun x => log x) (fun x => x⁻¹) (fun x => Ioi (log x)) (fun k => betaDens k b) (fun k => betaSurv k b) := by
  have cuts := less_cuts (beta_base hb)
  have b0 : 0 < b := by linarith
  have ins : ∀ x ∈ Ioo (0 : ℝ) 1, log x ∈ Iio (0 : ℝ) := fun x hx => log_neg hx.1 hx.2
  exact {
    base := beta_base hb
    ne := ⟨-1, by simp⟩
    into := ins
    runs := fun x hx => (cuts.1 _ (ins x hx)).1
    fails := fun x hx => by rw [compl_Ioi]; exact (cuts.1 _ (ins x hx)).2.1
    between := fun x hx x' hx' h => by
      have lt := log_lt_log hx.1 h
      refine ⟨Ioi_subset_Ioi lt.le, ?_⟩
      have e : Ioi (log x) \ Ioi (log x') = Ioc (log x) (log x') := by ext z; simp [not_lt]
      rw [e]; exact (cuts.2 _ (ins x hx) _ (ins x' hx') lt).1
    c0 := fun x hx => inv_pos.2 hx.1
    start := fun k hk => surv_one hk b0
    gone := fun k hk x hx h => surv_gone hk b0 (not_lt.1 fun q => hx ⟨h, q⟩)
    surv := fun k hk x hx => beta_outlives hk b0 hx.1
    dens := fun k hk x hx => beta_point hk b0 hx.1 }

lemma surv_turn (ha : 0 < a) (hb : 0 < b) (hx : x ∈ Ioo (0 : ℝ) 1) : betaSurv a b x = 1 - betaSurv b a (1 - x) := by
  have i := (beta_integrable (v := (b, a)) ⟨hb, ha⟩).1
  have e : betaSurv a b x = ∫ z in Iio (1 - x), betaDens b a z := by
    have := (Measure.measurePreserving_sub_left volume (1 : ℝ)).setIntegral_preimage_emb (MeasurableEquiv.subLeft (1 : ℝ)).measurableEmbedding (betaDens b a) (Iio (1 - x))
    rw [← this]; unfold betaSurv
    have s : (fun z : ℝ => 1 - z) ⁻¹' Iio (1 - x) = Ioi x := by ext z; simp
    rw [s]; exact setIntegral_congr_fun measurableSet_Ioi fun z _ => dens_turn a b z
  have t : (∫ z in Iic (1 - x), betaDens b a z) + betaSurv b a (1 - x) = 1 := by
    unfold betaSurv
    rw [← setIntegral_union (Iic_disjoint_Ioi le_rfl) measurableSet_Ioi i.integrableOn i.integrableOn, Iic_union_Ioi, setIntegral_univ]; exact (beta_integrable (v := (b, a)) ⟨hb, ha⟩).2
  rw [e, ← integral_Iic_eq_integral_Iio]; linarith

/-- The Beta with its first shape held, in `y = log(1 - x)`. -/
lemma beta_second_tilts (ha : 1 ≤ a) : Tilts (betaBase a) (Iio 0) (Ioo 0 1) (fun x => log (1 - x)) (fun x => (1 - x)⁻¹) (fun x => Iio (log (1 - x))) (fun k => betaDens a k) (fun k => betaSurv a k) := by
  have cuts := less_cuts (beta_base ha)
  have a0 : 0 < a := by linarith
  have ins : ∀ x ∈ Ioo (0 : ℝ) 1, log (1 - x) ∈ Iio (0 : ℝ) := fun x hx => log_neg (turned hx).1 (turned hx).2
  exact {
    base := beta_base ha
    ne := ⟨-1, by simp⟩
    into := ins
    runs := fun x hx => (cuts.1 _ (ins x hx)).2.2.1
    fails := fun x hx => by rw [compl_Iio]; exact (cuts.1 _ (ins x hx)).2.2.2
    between := fun x hx x' hx' h => by
      have lt := log_lt_log (turned hx').1 (by linarith : 1 - x' < 1 - x)
      refine ⟨Iio_subset_Iio lt.le, ?_⟩
      have e : Iio (log (1 - x)) \ Iio (log (1 - x')) = Ico (log (1 - x')) (log (1 - x)) := by ext z; simp [not_lt, and_comm]
      rw [e]; exact (cuts.2 _ (ins x' hx') _ (ins x hx) lt).2
    c0 := fun x hx => inv_pos.2 (turned hx).1
    start := fun k hk => surv_one a0 hk
    gone := fun k hk x hx h => surv_gone a0 hk (not_lt.1 fun q => hx ⟨h, q⟩)
    surv := fun k hk x hx => by
      have B0 : 0 < ∫ z, tilt (betaBase a) k z := by rw [beta_whole hk a0]; exact (beta_eq (v := (k, a)) ⟨hk, a0⟩).1
      have i := (beta_base ha).int k hk
      have e := setIntegral_union (Iic_disjoint_Ioi (le_refl (log (1 - x)))) measurableSet_Ioi (i.integrableOn (s := Iic (log (1 - x)))) i.integrableOn
      rw [Iic_union_Ioi, setIntegral_univ, integral_Iic_eq_integral_Iio] at e
      rw [surv_turn a0 hk hx, beta_outlives hk a0 (turned hx).1, eq_div_iff B0.ne', sub_mul, one_mul, div_mul_cancel₀ _ B0.ne', e]; ring
    dens := fun k hk x hx => by rw [dens_turn, beta_point hk a0 (turned hx).1] }

/-- **Theorem 7a** of gamma_beta_gompertz.rst for the Beta with `b ≥ 1` held, any rows without late entry, some unit known to have failed by an age below 1 (as where there is a best answer): an `a` at which the slope of the log-likelihood is zero is the best, and every other is lower. -/
theorem beta_second_held_one (hb : 1 ≤ b) (h : ∀ row ∈ rows, InUnit row) (some : ∃ row ∈ rows, FailedIn (Ioo 0 1) row) (ha : 0 < a) (flat : HasDerivAt (fun a => betaLogLik rows a b) 0 a) {a' : ℝ} (ha' : 0 < a') (hne : a' ≠ a) :
    betaLogLik rows a' b < betaLogLik rows a b := by
  have b0 : 0 < b := by linarith
  refine tilts_one_peak (beta_first_tilts hb) (fun x hx => hx.1) (beta_inAges h) ?_ ha flat ha' hne
  have F := beta_b_sweep b0
  obtain ⟨B, hB, fB⟩ := some
  have t := (sum_falls F (beta_inAges h) ⟨B, hB, (row_term F (beta_inAges h B hB)).2.2.2 fB⟩).comp (tendsto_neg_atTop_atBot.comp tendsto_log_atTop)
  refine t.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with k hk
  simp only [Function.comp, neg_neg, exp_log hk]
  exact (lawLogLik_whole (fun row hr => (h row hr).1) (surv_one hk b0)).symm

/-- **Theorem 7a** of gamma_beta_gompertz.rst for the Beta with `a ≥ 1` held, any rows without late entry, some unit known to have outlived an age above 0 (as where there is a best answer): a `b` at which the slope of the log-likelihood is zero is the best, and every other is lower. -/
theorem beta_first_held_one (ha : 1 ≤ a) (h : ∀ row ∈ rows, InUnit row) (some : ∃ row ∈ rows, Outlived (Ioo 0 1) row) (hb : 0 < b) (flat : HasDerivAt (fun b => betaLogLik rows a b) 0 b) {b' : ℝ} (hb' : 0 < b') (hne : b' ≠ b) :
    betaLogLik rows a b' < betaLogLik rows a b := by
  have a0 : 0 < a := by linarith
  refine tilts_one_peak (beta_second_tilts ha) (fun x hx => hx.1) (beta_inAges h) ?_ hb flat hb' hne
  have F := beta_a_sweep a0
  obtain ⟨B, hB, fB⟩ := some
  have t := (sum_falls F (beta_inAges h) ⟨B, hB, (row_term F (beta_inAges h B hB)).2.2.1 fB⟩).comp tendsto_log_atTop
  refine t.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with k hk
  simp only [Function.comp, exp_log hk]
  exact (lawLogLik_whole (fun row hr => (h row hr).1) (surv_one a0 hk)).symm

end Surpyval.GammaBetaGompertzHeld

#print axioms Surpyval.GammaBetaGompertzHeld.beta_first_held_one
#print axioms Surpyval.GammaBetaGompertzHeld.beta_second_held_one
