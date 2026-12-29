import SurpyvalProofs.OtherMeasuresTruthCounts

/-!
# The plotted chances go to the truth: the units

`docs/proofs/other_measures.rst`, the proofs of Theorems 29 and 33. Independent units of one law, each with an age of failure `T` and an age `C` at which it is taken off if it still runs, the two
independent of each other. With probability 1 the Nelson-Aalen chances go to the true ones, uniformly up to any age that a unit can still be on test at (`chance_uniform`); no two failures
are at one age (`no_ties`); and the shares of the units seen go to their chances (`share`).
-/

open Set Filter Topology Real MeasureTheory ProbabilityTheory
open Surpyval.OtherMeasuresTruthCounts

namespace Surpyval.OtherMeasuresTruthSample

variable {Ω : Type*} [MeasurableSpace Ω] {Pr : Measure Ω} [IsProbabilityMeasure Pr] {T : ℕ → Ω → ℝ} {C : ℕ → Ω → EReal} {G : ℝ → ℝ}

/-- Independent units of one law. The unit `k` fails at `T k` if it is not taken off before, at `C k`, which is independent of `T k`. `G z` is the chance of a failure up to `z`, and `G` is continuous.
Nothing is asked of the law of `C k`: it can be `⊤` (never taken off), one number for all units, or have any law. -/
structure Sample (Pr : Measure Ω) (T : ℕ → Ω → ℝ) (C : ℕ → Ω → EReal) (G : ℝ → ℝ) : Prop where
  /-- the units are independent -/
  units : iIndepFun (fun k ω => (T k ω, C k ω)) Pr
  /-- and alike -/
  alike : ∀ k, IdentDistrib (fun ω => (T k ω, C k ω)) (fun ω => (T 0 ω, C 0 ω)) Pr Pr
  /-- the age of failure is independent of the age at which the unit is taken off -/
  apart : IndepFun (T 0) (C 0) Pr
  law : ∀ z, Pr.real {ω | T 0 ω ≤ z} = G z
  cont : Continuous G

/-- A set of outcomes is what it shares with another, and the rest. -/
lemma real_split {A B : Set Ω} (hB : NullMeasurableSet B Pr) : Pr.real (A \ B) + Pr.real (A ∩ B) = Pr.real A := by
  have := measure_inter_add_sdiff₀ A hB
  unfold Measure.real
  rw [← this, ENNReal.toReal_add (measure_ne_top _ _) (measure_ne_top _ _), add_comm]

section
variable (h : Sample Pr T C G)
include h

omit [IsProbabilityMeasure Pr] in
lemma pair_meas : AEMeasurable (fun ω => (T 0 ω, C 0 ω)) Pr := (h.alike 0).aemeasurable_fst
omit [IsProbabilityMeasure Pr] in
lemma T_meas : AEMeasurable (T 0) Pr := measurable_fst.comp_aemeasurable (pair_meas h)
omit [IsProbabilityMeasure Pr] in
lemma C_meas : AEMeasurable (C 0) Pr := measurable_snd.comp_aemeasurable (pair_meas h)

open Classical in
/-- The law of large numbers for the share of the units with a property. -/
lemma share {E : Set (ℝ × EReal)} (hE : MeasurableSet E) :
    ∀ᵐ ω ∂Pr, Tendsto (fun n : ℕ => (((Finset.range n).filter fun k => (T k ω, C k ω) ∈ E).card : ℝ) / n) atTop (𝓝 (Pr.real {ω | (T 0 ω, C 0 ω) ∈ E})) := by
  have m : Measurable (E.indicator fun _ => (1:ℝ)) := measurable_const.indicator hE
  have nm : NullMeasurableSet {ω | (T 0 ω, C 0 ω) ∈ E} Pr := (pair_meas h).nullMeasurableSet_preimage hE
  have e : ∀ k, (fun ω => E.indicator (fun _ => (1:ℝ)) (T k ω, C k ω)) = {ω | (T k ω, C k ω) ∈ E}.indicator fun _ => 1 := fun k => rfl
  have s := strong_law_ae_real (fun k ω => E.indicator (fun _ => (1:ℝ)) (T k ω, C k ω)) (by rw [e]; exact (integrable_const _).indicator₀ nm)
    (fun _ _ hij => (h.units.indepFun hij).comp m m) fun k => (h.alike k).comp m
  have i : ∫ ω, E.indicator (fun _ => (1:ℝ)) (T 0 ω, C 0 ω) ∂Pr = Pr.real {ω | (T 0 ω, C 0 ω) ∈ E} := by
    rw [e, integral_indicator₀ nm]; simp
  rw [i] at s
  filter_upwards [s] with ω hω
  refine hω.congr fun n => ?_
  congr 1
  simp only [Set.indicator_apply]
  rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul, mul_one]

omit [IsProbabilityMeasure Pr] in
/-- The law of large numbers for any number worked out from one unit. -/
lemma mean_law {f : ℝ × EReal → ℝ} (hf : Measurable f) (hi : Integrable (fun ω => f (T 0 ω, C 0 ω)) Pr) :
    ∀ᵐ ω ∂Pr, Tendsto (fun n : ℕ => (∑ k ∈ Finset.range n, f (T k ω, C k ω)) / n) atTop (𝓝 (∫ ω, f (T 0 ω, C 0 ω) ∂Pr)) :=
  strong_law_ae_real (fun k ω => f (T k ω, C k ω)) hi (fun _ _ hij => (h.units.indepFun hij).comp hf hf) fun k => (h.alike k).comp hf

/-! ## The law of the age of failure -/

lemma law_prob : IsProbabilityMeasure (Pr.map (T 0)) := (Measure.isProbabilityMeasure_map_iff (T_meas h)).2 inferInstance

lemma law_eq : (cdf (Pr.map (T 0)) : ℝ → ℝ) = G := by
  have := law_prob h
  funext z
  rw [cdf_eq_real, ← h.law z, map_measureReal_apply_of_aemeasurable (T_meas h) measurableSet_Iic]; rfl

lemma G_mono : Monotone G := law_eq h ▸ monotone_cdf _
lemma G_low : Tendsto G atBot (𝓝 0) := law_eq h ▸ tendsto_cdf_atBot _
lemma G_high : Tendsto G atTop (𝓝 1) := law_eq h ▸ tendsto_cdf_atTop _
lemma G_nonneg (z : ℝ) : 0 ≤ G z := (G_mono h).le_of_tendsto (G_low h) z
lemma G_le_one (z : ℝ) : G z ≤ 1 := (G_mono h).ge_of_tendsto (G_high h) z

lemma no_atom : NullSingletonClass (Pr.map (T 0)) := by
  have := law_prob h
  refine ⟨fun x => ?_⟩
  rw [← measure_cdf (Pr.map (T 0)), StieltjesFunction.measure_singleton]
  have : Function.leftLim (cdf (Pr.map (T 0))) x = cdf (Pr.map (T 0)) x := by
    rw [law_eq h]; exact ContinuousWithinAt.leftLim_eq (h.cont.continuousAt.continuousWithinAt)
  rw [this, sub_self, ENNReal.ofReal_zero]

/-- With probability 1 no two units have one age of failure. -/
lemma no_ties : ∀ᵐ ω ∂Pr, ∀ i j, T i ω = T j ω → i = j := by
  rw [ae_all_iff]; intro i
  rw [ae_all_iff]; intro j
  rcases eq_or_ne i j with rfl | hij
  · exact .of_forall fun _ _ => rfl
  have mi : ∀ k, IdentDistrib (T k) (T 0) Pr Pr := fun k => (h.alike k).comp measurable_fst
  have ind : IndepFun (T i) (T j) Pr := (h.units.indepFun hij).comp measurable_fst measurable_fst
  have e := (indepFun_iff_map_prod_eq_prod_map_map (mi i).aemeasurable_fst (mi j).aemeasurable_fst).1 ind
  rw [(mi i).map_eq, (mi j).map_eq] at e
  have := law_prob h
  have na := no_atom h
  have z : (Pr.map (T 0)).prod (Pr.map (T 0)) {q | q.1 = q.2} = 0 := by
    rw [Measure.prod_apply (measurableSet_eq_fun measurable_fst measurable_snd), lintegral_eq_zero_iff' (by
      exact (measurable_measure_prodMk_left (measurableSet_eq_fun measurable_fst measurable_snd)).aemeasurable)]
    refine .of_forall fun x => ?_
    have : Prod.mk x ⁻¹' {q : ℝ × ℝ | q.1 = q.2} = {x} := by ext y; simp [eq_comm]
    simp only [this, measure_singleton, Pi.zero_apply]
  rw [← e, Measure.map_apply_of_aemeasurable ((mi i).aemeasurable_fst.prodMk (mi j).aemeasurable_fst) (measurableSet_eq_fun measurable_fst measurable_snd)] at z
  refine (measure_eq_zero_iff_ae_notMem.1 z).mono fun ω hω k => absurd k hω

/-! ## The two shares -/

omit h in
/-- The chance that a unit is seen to fail up to `z`. -/
noncomputable def failShare (Pr : Measure Ω) (T : ℕ → Ω → ℝ) (C : ℕ → Ω → EReal) (z : ℝ) : ℝ := Pr.real {ω | Fails (T · ω) (C · ω) 0 ∧ T 0 ω ≤ z}
/-- The chance that it is on test just before `z`. -/
noncomputable def testShare (Pr : Measure Ω) (T : ℕ → Ω → ℝ) (C : ℕ → Ω → EReal) (z : ℝ) : ℝ := Pr.real {ω | z ≤ T 0 ω ∧ (z : EReal) ≤ C 0 ω}
/-- The chance that it is not taken off before `z`. -/
noncomputable def kept (Pr : Measure Ω) (C : ℕ → Ω → EReal) (z : ℝ) : ℝ := Pr.real {ω | (z : EReal) ≤ C 0 ω}

omit [IsProbabilityMeasure Pr] in
lemma apart_mul {E : Set ℝ} {E' : Set EReal} (hE : MeasurableSet E) (hE' : MeasurableSet E') : Pr.real (T 0 ⁻¹' E ∩ C 0 ⁻¹' E') = Pr.real (T 0 ⁻¹' E) * Pr.real (C 0 ⁻¹' E') := by
  unfold Measure.real
  rw [h.apart.measure_inter_preimage_eq_mul _ _ hE hE', ENNReal.toReal_mul]

/-- A failure in a stretch and what is said of `C`, together. -/
lemma cell_prod {x y : ℝ} (hxy : x ≤ y) (z : ℝ) : Pr.real {ω | (x < T 0 ω ∧ T 0 ω ≤ y) ∧ (z : EReal) ≤ C 0 ω} = (G y - G x) * kept Pr C z := by
  have e : Pr.real {ω | x < T 0 ω ∧ T 0 ω ≤ y} = G y - G x := by
    have nm : NullMeasurableSet {ω | T 0 ω ≤ x} Pr := (T_meas h).nullMeasurableSet_preimage measurableSet_Iic
    have := real_split (A := {ω | T 0 ω ≤ y}) nm
    have a : {ω | T 0 ω ≤ y} \ {ω | T 0 ω ≤ x} = {ω | x < T 0 ω ∧ T 0 ω ≤ y} := by ext ω; simp [and_comm]
    have b : {ω | T 0 ω ≤ y} ∩ {ω | T 0 ω ≤ x} = {ω | T 0 ω ≤ x} := by ext ω; simp only [mem_inter_iff, mem_ofPred_eq]; exact ⟨fun k => k.2, fun k => ⟨k.trans hxy, k⟩⟩
    rw [a, b, h.law, h.law] at this; linarith
  have := apart_mul h (measurableSet_Ioc (a := x) (b := y)) (measurableSet_Ici (a := (z : EReal)))
  rw [← e]; exact this

omit [IsProbabilityMeasure Pr] in
lemma first_prod (y z : ℝ) : Pr.real {ω | T 0 ω ≤ y ∧ (z : EReal) ≤ C 0 ω} = G y * kept Pr C z := by
  have := apart_mul h (measurableSet_Iic (a := y)) (measurableSet_Ici (a := (z : EReal)))
  rw [← h.law]; exact this

lemma test_prod (z : ℝ) : testShare Pr T C z = (1 - G z) * kept Pr C z := by
  have := apart_mul h (measurableSet_Ici (a := z)) (measurableSet_Ici (a := (z : EReal)))
  have pr := law_prob h
  have na := no_atom h
  have e : Pr.real (T 0 ⁻¹' Ici z) = 1 - G z := by
    rw [← map_measureReal_apply_of_aemeasurable (T_meas h) measurableSet_Ici, measureReal_congr Ioi_ae_eq_Ici.symm, ← compl_Iic, probReal_compl_eq_one_sub measurableSet_Iic,
      map_measureReal_apply_of_aemeasurable (T_meas h) measurableSet_Iic, ← h.law]; rfl
  rw [e] at this; exact this

omit h in
lemma log_bounds {g g' : ℝ} (h1 : g ≤ g') (h2 : g' < 1) : g' - g ≤ (-log (1 - g') - -log (1 - g)) * (1 - g) ∧ (-log (1 - g') - -log (1 - g)) * (1 - g') ≤ g' - g := by
  have a : 0 < 1 - g' := by linarith
  have b : 0 < 1 - g := by linarith
  constructor
  · have := log_le_sub_one_of_pos (div_pos a b)
    rw [log_div a.ne' b.ne'] at this
    have := mul_le_mul_of_nonneg_right this b.le
    rw [sub_mul (_ / _), div_mul_cancel₀ _ b.ne'] at this
    linarith
  · have := log_le_sub_one_of_pos (div_pos b a)
    rw [log_div b.ne' a.ne'] at this
    have := mul_le_mul_of_nonneg_right this a.le
    rw [sub_mul (_ / _), div_mul_cancel₀ _ a.ne'] at this
    linarith

lemma fail_cell {x y : ℝ} (hxy : x ≤ y) : failShare Pr T C y - failShare Pr T C x = Pr.real {ω | (x < T 0 ω ∧ T 0 ω ≤ y) ∧ Fails (T · ω) (C · ω) 0} := by
  have m : MeasurableSet {q : ℝ × EReal | (q.1 : EReal) ≤ q.2 ∧ q.1 ≤ x} :=
    (measurableSet_le (measurable_coe_real_ereal.comp measurable_fst) measurable_snd).inter (measurable_fst measurableSet_Iic)
  have nm : NullMeasurableSet {ω | Fails (T · ω) (C · ω) 0 ∧ T 0 ω ≤ x} Pr := (pair_meas h).nullMeasurableSet_preimage m
  have := real_split (A := {ω | Fails (T · ω) (C · ω) 0 ∧ T 0 ω ≤ y}) nm
  have a : {ω | Fails (T · ω) (C · ω) 0 ∧ T 0 ω ≤ y} \ {ω | Fails (T · ω) (C · ω) 0 ∧ T 0 ω ≤ x} = {ω | (x < T 0 ω ∧ T 0 ω ≤ y) ∧ Fails (T · ω) (C · ω) 0} := by
    ext ω; simp only [Set.mem_sdiff, mem_ofPred_eq, not_and, not_le]; tauto
  have b : {ω | Fails (T · ω) (C · ω) 0 ∧ T 0 ω ≤ y} ∩ {ω | Fails (T · ω) (C · ω) 0 ∧ T 0 ω ≤ x} = {ω | Fails (T · ω) (C · ω) 0 ∧ T 0 ω ≤ x} := by
    ext ω; simp only [mem_inter_iff, mem_ofPred_eq]; exact ⟨fun k => k.2, fun k => ⟨⟨k.1, k.2.trans hxy⟩, k⟩⟩
  rw [a, b] at this; unfold failShare; linarith

lemma fail_le {x y : ℝ} (hxy : x ≤ y) : failShare Pr T C y - failShare Pr T C x ≤ G y - G x := by
  have : Pr.real {ω | (x < T 0 ω ∧ T 0 ω ≤ y) ∧ Fails (T · ω) (C · ω) 0} ≤ Pr.real {ω | (x < T 0 ω ∧ T 0 ω ≤ y) ∧ ((x : ℝ) : EReal) ≤ C 0 ω} :=
    measureReal_mono (fun ω k => ⟨k.1, (EReal.coe_le_coe_iff.2 k.1.1.le).trans k.2⟩) (measure_ne_top _ _)
  rw [cell_prod h hxy, ← fail_cell h hxy] at this
  exact this.trans (mul_le_of_le_one_right (sub_nonneg.2 (G_mono h hxy)) measureReal_le_one)

omit h in
lemma fail_mono : Monotone (failShare Pr T C) := fun _ _ hxy => measureReal_mono (fun _ k => ⟨k.1, k.2.trans hxy⟩) (measure_ne_top _ _)

lemma fail_cont : Continuous (failShare Pr T C) := by
  refine continuous_iff_continuousAt.2 fun x => ?_
  have g : Tendsto (fun y => |G y - G x|) (𝓝 x) (𝓝 0) := by
    simpa using ((h.cont.tendsto x).sub_const (G x)).abs
  refine tendsto_iff_dist_tendsto_zero.2 (squeeze_zero (fun _ => dist_nonneg) (fun y => ?_) g)
  rw [Real.dist_eq]
  rcases le_total x y with k | k
  · rw [abs_of_nonneg (sub_nonneg.2 (fail_mono k)), abs_of_nonneg (sub_nonneg.2 (G_mono h k))]; exact fail_le h k
  · rw [abs_of_nonpos (sub_nonpos.2 (fail_mono k)), abs_of_nonpos (sub_nonpos.2 (G_mono h k))]; linarith [fail_le h k]

lemma fail_le_G (z : ℝ) : failShare Pr T C z ≤ G z := by
  rw [← h.law]; exact measureReal_mono (fun _ k => k.2) (measure_ne_top _ _)

lemma fail_low : Tendsto (failShare Pr T C) atBot (𝓝 0) := squeeze_zero (fun _ => measureReal_nonneg) (fail_le_G h) (G_low h)

lemma G_lt_one {a : ℝ} (ha : 0 < testShare Pr T C a) : G a < 1 := by
  rw [test_prod h] at ha
  by_contra k
  have := mul_nonpos_of_nonpos_of_nonneg (show 1 - G a ≤ 0 by linarith) (measureReal_nonneg : 0 ≤ kept Pr C a)
  exact absurd ha this.not_gt

/-- What the counts go to is as `Limits` asks, with the cumulative hazard `- log (1 - G)`. -/
lemma limits {a : ℝ} (ha : 0 < testShare Pr T C a) : Limits (failShare Pr T C) (testShare Pr T C) (fun z => -log (1 - G z)) a := by
  have lt : ∀ x ≤ a, G x < 1 := fun x hx => (G_mono h hx).trans_lt (G_lt_one h ha)
  have q0 : ∀ x, 0 ≤ kept Pr C x := fun x => measureReal_nonneg
  refine ⟨fail_cont h, fail_mono, fail_low h, fun x y hxy => ?_, ha, fun x hx => ⟨?_, ?_⟩, fun x y hxy hy => ⟨?_, ?_⟩⟩
  · exact measureReal_mono (fun ω k => ⟨hxy.trans k.1, (EReal.coe_le_coe_iff.2 hxy).trans k.2⟩) (measure_ne_top _ _)
  · exact neg_nonneg.2 (log_nonpos (by linarith [lt x hx]) (by linarith [G_nonneg h x]))
  · have b := (log_bounds (G_nonneg h x) (lt x hx)).2
    simp only [sub_zero, log_one, neg_zero] at b
    have m : Pr.real {ω | T 0 ω ≤ x ∧ (x : EReal) ≤ C 0 ω} ≤ failShare Pr T C x :=
      measureReal_mono (fun ω k => ⟨(EReal.coe_le_coe_iff.2 k.1).trans k.2, k.1⟩) (measure_ne_top _ _)
    rw [first_prod h] at m
    rw [test_prod h, ← mul_assoc]
    exact (mul_le_mul_of_nonneg_right b (q0 x)).trans m
  · have b := (log_bounds (G_mono h hxy) (lt y hy)).1
    have m : Pr.real {ω | (x < T 0 ω ∧ T 0 ω ≤ y) ∧ Fails (T · ω) (C · ω) 0} ≤ Pr.real {ω | (x < T 0 ω ∧ T 0 ω ≤ y) ∧ ((x : ℝ) : EReal) ≤ C 0 ω} :=
      measureReal_mono (fun ω k => ⟨k.1, (EReal.coe_le_coe_iff.2 k.1.1.le).trans k.2⟩) (measure_ne_top _ _)
    rw [cell_prod h hxy, ← fail_cell h hxy] at m
    rw [test_prod h, ← mul_assoc]
    exact m.trans (mul_le_mul_of_nonneg_right b (q0 x))
  · have b := (log_bounds (G_mono h hxy) (lt y hy)).2
    have m : Pr.real {ω | (x < T 0 ω ∧ T 0 ω ≤ y) ∧ ((y : ℝ) : EReal) ≤ C 0 ω} ≤ Pr.real {ω | (x < T 0 ω ∧ T 0 ω ≤ y) ∧ Fails (T · ω) (C · ω) 0} :=
      measureReal_mono (fun ω k => ⟨k.1, (EReal.coe_le_coe_iff.2 k.1.2).trans k.2⟩) (measure_ne_top _ _)
    rw [cell_prod h hxy, ← fail_cell h hxy] at m
    rw [test_prod h, ← mul_assoc]
    exact (mul_le_mul_of_nonneg_right b (q0 y)).trans m

/-- The counts go to their limits at the ages of a grid. -/
lemma counts (a : ℝ) : ∀ᵐ ω ∂Pr, Counts (T · ω) (C · ω) (failShare Pr T C) (testShare Pr T C) a := by
  refine (ae_ball_iff (grid_countable a)).2 fun x _ => ?_
  have m1 : MeasurableSet {q : ℝ × EReal | (q.1 : EReal) ≤ q.2 ∧ q.1 ≤ x} :=
    (measurableSet_le (measurable_coe_real_ereal.comp measurable_fst) measurable_snd).inter (measurable_fst measurableSet_Iic)
  have m2 : MeasurableSet {q : ℝ × EReal | x ≤ q.1 ∧ (x : EReal) ≤ q.2} := (measurable_fst measurableSet_Ici).inter (measurable_snd measurableSet_Ici)
  filter_upwards [share h m1, share h m2] with ω h1 h2
  exact ⟨h1.congr fun n => by unfold failed Fails; congr!, h2.congr fun n => by unfold onTest; congr!⟩

/-- **The middle** of the proof of Theorem 29 of other_measures.rst. With probability 1 the Nelson-Aalen chances of failure go to the true ones, uniformly over the ages up to `a`, if a unit can still be
on test at `a`. -/
theorem chance_uniform {a : ℝ} (ha : 0 < testShare Pr T C a) : ∀ᵐ ω ∂Pr, ∀ ε > 0, ∀ᶠ n in atTop, ∀ x ≤ a, |chance (T · ω) (C · ω) n x - G x| ≤ ε := by
  exact (counts h a).mono fun ω hω => chance_along (limits h ha) hω h.cont (G_mono h) (G_low h) (G_lt_one h ha)

/-! ## An age that hardly any unit is seen after -/

/-- The chance that a unit is seen after `z`. -/
noncomputable def overShare (Pr : Measure Ω) (T : ℕ → Ω → ℝ) (C : ℕ → Ω → EReal) (z : ℝ) : ℝ := Pr.real {ω | z < T 0 ω ∧ (z : EReal) < C 0 ω}

lemma tail_le (z : ℝ) : Pr.real {ω | z < T 0 ω} ≤ 1 - G z := by
  have nm : NullMeasurableSet {ω | T 0 ω ≤ z} Pr := (T_meas h).nullMeasurableSet_preimage measurableSet_Iic
  have := real_split (A := univ) nm
  rw [univ_inter, h.law, probReal_univ] at this
  have e : univ \ {ω | T 0 ω ≤ z} = {ω | z < T 0 ω} := by ext ω; simp
  rw [e] at this; linarith

omit h in
lemma over_anti : Antitone (overShare Pr T C) := fun _ _ hxy =>
  measureReal_mono (fun _ k => ⟨hxy.trans_lt k.1, (EReal.coe_le_coe_iff.2 hxy).trans_lt k.2⟩) (measure_ne_top _ _)

/-- If units are seen to fail at all, there is an age at which one can still be on test, and after which the chance to see one is as small as one likes. It is the last age that a unit can be seen at, if
that has a chance above 0, and else one a little before. -/
lemma exists_end (some : 0 < Pr.real {ω | Fails (T · ω) (C · ω) 0}) {ε : ℝ} (hε : 0 < ε) : ∃ a, 0 < testShare Pr T C a ∧ overShare Pr T C a ≤ ε := by
  have step : ∀ (n : ℕ), (0:ℝ) < 1 / ((n:ℝ) + 1) := fun n => by positivity
  by_cases bdd : BddBelow {z | overShare Pr T C z ≤ ε}
  · have ne : {z | overShare Pr T C z ≤ ε}.Nonempty := by
      have : Tendsto (fun z => 1 - G z) atTop (𝓝 0) := by simpa using (G_high h).const_sub 1
      obtain ⟨z, hz⟩ := (this.eventually (ge_mem_nhds hε)).exists
      have m : overShare Pr T C z ≤ Pr.real {ω | z < T 0 ω} := measureReal_mono (fun ω k => k.1) (measure_ne_top _ _)
      exact ⟨z, m.trans ((tail_le h z).trans hz)⟩
    set s := sInf {z | overShare Pr T C z ≤ ε} with hs
    refine ⟨s, ?_, ?_⟩
    · -- just before `s` the chance is above `ε`
      set E : ℕ → Set Ω := fun n => {ω | s - 1 / ((n:ℝ) + 1) < T 0 ω ∧ ((s - 1 / ((n:ℝ) + 1) : ℝ) : EReal) < C 0 ω} with hE
      have anti : Antitone E := fun m n hmn ω k => by
        have : s - 1 / ((m:ℝ) + 1) ≤ s - 1 / ((n:ℝ) + 1) := by
          have := one_div_le_one_div_of_le (by positivity : (0:ℝ) < m + 1) (by exact_mod_cast Nat.succ_le_succ hmn : (m:ℝ) + 1 ≤ n + 1); linarith
        exact ⟨this.trans_lt k.1, (EReal.coe_le_coe_iff.2 this).trans_lt k.2⟩
      have nm : ∀ n, NullMeasurableSet (E n) Pr := fun n =>
        (pair_meas h).nullMeasurableSet_preimage ((measurable_fst measurableSet_Ioi).inter (measurable_snd measurableSet_Ioi))
      have lim := tendsto_measure_iInter_atTop (μ := Pr) nm anti ⟨0, measure_ne_top _ _⟩
      have lim' := (ENNReal.tendsto_toReal (measure_ne_top _ _)).comp lim
      have big : ε ≤ Pr.real (⋂ n, E n) := ge_of_tendsto' lim' fun n => by
        by_contra k
        have : s ≤ s - 1 / ((n:ℝ) + 1) := csInf_le bdd (show overShare Pr T C _ ≤ ε from (not_le.1 k).le)
        linarith [step n]
      refine hε.trans_le (big.trans (measureReal_mono (fun ω k => ?_) (measure_ne_top _ _)))
      rw [mem_iInter] at k
      have far : ∀ r < s, ∃ n : ℕ, r < s - 1 / ((n:ℝ) + 1) := fun r hr => by
        obtain ⟨n, hn⟩ := exists_nat_one_div_lt (sub_pos.2 hr); exact ⟨n, by linarith⟩
      constructor
      · refine le_of_forall_lt fun r hr => ?_
        obtain ⟨n, hn⟩ := far r hr
        exact hn.trans (k n).1
      · by_contra e
        obtain ⟨r, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.1 (not_le.1 e)
        obtain ⟨n, hn⟩ := far r (EReal.coe_lt_coe_iff.1 h2)
        exact absurd ((h1.trans (EReal.coe_lt_coe_iff.2 hn)).trans (k n).2) (lt_irrefl _)
    · set E : ℕ → Set Ω := fun n => {ω | s + 1 / ((n:ℝ) + 1) < T 0 ω ∧ ((s + 1 / ((n:ℝ) + 1) : ℝ) : EReal) < C 0 ω} with hE
      have mono : Monotone E := fun m n hmn ω k => by
        have : s + 1 / ((n:ℝ) + 1) ≤ s + 1 / ((m:ℝ) + 1) := by
          have := one_div_le_one_div_of_le (by positivity : (0:ℝ) < m + 1) (by exact_mod_cast Nat.succ_le_succ hmn : (m:ℝ) + 1 ≤ n + 1); linarith
        exact ⟨this.trans_lt k.1, (EReal.coe_le_coe_iff.2 this).trans_lt k.2⟩
      have lim := tendsto_measure_iUnion_atTop (μ := Pr) mono
      have lim' := (ENNReal.tendsto_toReal (measure_ne_top _ _)).comp lim
      have small : Pr.real (⋃ n, E n) ≤ ε := le_of_tendsto' lim' fun n => by
        obtain ⟨b, hb, lt⟩ := exists_lt_of_csInf_lt ne (show s < s + 1 / ((n:ℝ) + 1) by linarith [step n])
        exact (over_anti lt.le).trans hb
      refine (measureReal_mono (fun ω k => ?_) (measure_ne_top _ _)).trans small
      obtain ⟨r, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.1 k.2
      have h1' : s < r := EReal.coe_lt_coe_iff.1 h1
      obtain ⟨n, hn⟩ := exists_nat_one_div_lt (sub_pos.2 (lt_min k.1 h1'))
      refine mem_iUnion.2 ⟨n, ?_, ?_⟩
      · linarith [min_le_left (T 0 ω) r]
      · exact (EReal.coe_lt_coe_iff.2 (by linarith [min_le_right (T 0 ω) r])).trans h2
  · -- every age is one after which hardly any unit is seen
    have low := (G_low h).eventually (gt_mem_nhds some)
    obtain ⟨z, hz⟩ := low.exists
    refine ⟨z, ?_, ?_⟩
    · have nm : NullMeasurableSet {ω | T 0 ω ≤ z} Pr := (T_meas h).nullMeasurableSet_preimage measurableSet_Iic
      have := real_split (A := {ω | Fails (T · ω) (C · ω) 0}) nm
      have a : Pr.real ({ω | Fails (T · ω) (C · ω) 0} ∩ {ω | T 0 ω ≤ z}) ≤ G z := by rw [← h.law]; exact measureReal_mono (fun _ k => k.2) (measure_ne_top _ _)
      have b : Pr.real ({ω | Fails (T · ω) (C · ω) 0} \ {ω | T 0 ω ≤ z}) ≤ testShare Pr T C z :=
        measureReal_mono (fun ω k => ⟨(not_le.1 k.2).le, (EReal.coe_le_coe_iff.2 (not_le.1 k.2).le).trans k.1⟩) (measure_ne_top _ _)
      linarith
    · obtain ⟨y, hy, lt⟩ := not_bddBelow_iff.1 bdd z
      exact (over_anti lt.le).trans hy

/-- In the end the share seen to fail up to `z` is as near as one likes to the whole share seen to fail. -/
lemma fail_high (some : 0 < Pr.real {ω | Fails (T · ω) (C · ω) 0}) : ∃ z, 0 < failShare Pr T C z := by
  have : Tendsto (fun z => 1 - G z) atTop (𝓝 0) := by simpa using (G_high h).const_sub 1
  obtain ⟨z, hz⟩ := (this.eventually (gt_mem_nhds some)).exists
  refine ⟨z, ?_⟩
  have nm : NullMeasurableSet {ω | T 0 ω ≤ z} Pr := (T_meas h).nullMeasurableSet_preimage measurableSet_Iic
  have := real_split (A := {ω | Fails (T · ω) (C · ω) 0}) nm
  have a : Pr.real ({ω | Fails (T · ω) (C · ω) 0} \ {ω | T 0 ω ≤ z}) ≤ 1 - G z := by
    refine le_trans (measureReal_mono (s₂ := {ω | z < T 0 ω}) (fun ω k => (not_le.1 k.2 : z < T 0 ω)) (measure_ne_top _ _)) (tail_le h z)
  have b : Pr.real ({ω | Fails (T · ω) (C · ω) 0} ∩ {ω | T 0 ω ≤ z}) = failShare Pr T C z := rfl
  linarith

end

/-- What rises without a jump from 0 to `v` or more has two stretches apart over each of which it rises. -/
lemma two_stretches {A : ℝ → ℝ} (cont : Continuous A) (mono : Monotone A) (low : Tendsto A atBot (𝓝 0)) {v z : ℝ} (hv : 0 < v) (hz : v ≤ A z) :
    ∃ l r l' r', l < r ∧ r < l' ∧ l' < r' ∧ 0 < A l ∧ A l < A r ∧ A l' < A r' ∧ A r' < v := by
  have lev : ∀ q ∈ Ioo (0:ℝ) 1, ∃ x, A x = q * v := fun q hq => by
    obtain ⟨y, hy⟩ := (low.eventually (ge_mem_nhds (mul_pos hq.1 hv))).exists
    exact mem_range_of_exists_le_of_exists_ge cont ⟨y, hy⟩ ⟨z, (mul_le_of_le_one_left hv.le hq.2.le).trans hz⟩
  obtain ⟨l, hl⟩ := lev (1/5) (by constructor <;> norm_num)
  obtain ⟨r, hr⟩ := lev (2/5) (by constructor <;> norm_num)
  obtain ⟨l', hl'⟩ := lev (3/5) (by constructor <;> norm_num)
  obtain ⟨r', hr'⟩ := lev (4/5) (by constructor <;> norm_num)
  have o : ∀ x y, A x < A y → x < y := fun x y k => by by_contra e; exact absurd (mono (not_lt.1 e)) k.not_ge
  exact ⟨l, r, l', r', o _ _ (by linarith), o _ _ (by linarith), o _ _ (by linarith), by linarith, by linarith, by linarith, by linarith⟩

end Surpyval.OtherMeasuresTruthSample

#print axioms Surpyval.OtherMeasuresTruthSample.no_ties
#print axioms Surpyval.OtherMeasuresTruthSample.chance_uniform
#print axioms Surpyval.OtherMeasuresTruthSample.exists_end
