import SurpyvalProofs.PhOneCurveNormalEnds

/-!
# A normal law with a very large spread

For Theorem 7a (b) and (c) of `docs/proofs/ph_one_curve.rst`. With `η = m / σ²` and `v = 1 / (2σ²)` a normal density is in proportion to `e^(ηy - vy²)`, and as `v → 0` a row in a window comes to what it adds under the law in proportion to `e^(ηy)` (`limitRow`; `row_up`, `row_low`). Where `η` goes off to the wrong side a row goes to minus infinity (`row_lost`).
-/

open Real Set Filter Topology MeasureTheory
open scoped ENNReal

namespace Surpyval.PhOneCurveNormalTilt

open Surpyval.PhOneCurveNormalEnds

/-! ## The masses -/

/-- `∫ e^(ηy - vy²) dy` over a stretch; it can be infinite where `v = 0`. -/
noncomputable def tilt (v η : ℝ) (a b : EReal) : ℝ≥0∞ := ∫⁻ y in stretch a b, ENNReal.ofReal (exp (η * y - v * y ^ 2))

/-- `∫ e^(ηy) dy` over a stretch. -/
noncomputable def flat (η : ℝ) (a b : EReal) : ℝ≥0∞ := ∫⁻ y in stretch a b, ENNReal.ofReal (exp (η * y))

lemma tilt_mono (v η : ℝ) {l a b r : EReal} (h1 : l ≤ a) (h2 : b ≤ r) : tilt v η a b ≤ tilt v η l r := lintegral_mono_set (stretch_mono h1 h2)
lemma flat_mono (η : ℝ) {l a b r : EReal} (h1 : l ≤ a) (h2 : b ≤ r) : flat η a b ≤ flat η l r := lintegral_mono_set (stretch_mono h1 h2)

lemma weight_integrable {v : ℝ} (hv : 0 < v) (η : ℝ) : Integrable fun y : ℝ => exp (η * y - v * y ^ 2) := by
  have := ((integrable_exp_neg_mul_sq hv).comp_sub_right (η / (2 * v))).const_mul (exp (η ^ 2 / (4 * v)))
  refine this.congr (Eventually.of_forall fun y => ?_)
  simp only
  rw [← exp_add]; congr 1; field_simp; ring

/-- With `v > 0` the mass is a number. -/
lemma tilt_eq {v : ℝ} (hv : 0 < v) (η : ℝ) (a b : EReal) : tilt v η a b = ENNReal.ofReal (∫ y in stretch a b, exp (η * y - v * y ^ 2)) :=
  (ofReal_integral_eq_lintegral_ofReal (weight_integrable hv η).integrableOn (Eventually.of_forall fun _ => (exp_pos _).le)).symm

lemma tilt_lt_top {v : ℝ} (hv : 0 < v) (η : ℝ) (a b : EReal) : tilt v η a b < ⊤ := by rw [tilt_eq hv]; exact ENNReal.ofReal_lt_top

lemma tilt_real {v : ℝ} (hv : 0 < v) (η : ℝ) (a b : EReal) : (tilt v η a b).toReal = ∫ y in stretch a b, exp (η * y - v * y ^ 2) := by
  rw [tilt_eq hv, ENNReal.toReal_ofReal (integral_nonneg fun _ => (exp_pos _).le)]

lemma stretch_pos {a b : EReal} (hab : a < b) : 0 < volume (stretch a b) := by
  obtain ⟨x, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.1 hab
  exact (stretch_open a b).measure_pos _ ⟨x, h1, h2⟩

lemma tilt_pos (v η : ℝ) {a b : EReal} (hab : a < b) : 0 < tilt v η a b := by
  refine (setLIntegral_pos_iff (by fun_prop)).2 ?_
  have : Function.support (fun y : ℝ => ENNReal.ofReal (exp (η * y - v * y ^ 2))) = univ := by ext y; simp [exp_pos]
  rw [this, univ_inter]; exact stretch_pos hab

lemma flat_eq (η : ℝ) (a b : EReal) : flat η a b = tilt 0 η a b := by simp [flat, tilt]

lemma flat_empty (η : ℝ) {a b : EReal} (h : b ≤ a) : flat η a b = 0 := by
  have : stretch a b = ∅ := by ext y; simp only [stretch, mem_ofPred_eq, mem_empty_iff_false, iff_false, not_and, not_lt]; exact fun h1 => h.trans h1.le
  simp [flat, this]

lemma tilt_parts (v η : ℝ) {l a b : EReal} (h1 : l ≤ a) (h2 : a ≤ b) : tilt v η l b = tilt v η l a + tilt v η a b := by
  unfold tilt
  rw [setLIntegral_congr (stretch_parts h1 h2)]
  exact lintegral_union (stretch_meas a b) (stretch_disjoint l a b)

/-- The mass of `e^(ηy)` over a stretch is infinite if and only if the stretch goes on without an end on a side to which `e^(ηy)` does not fall. -/
theorem flat_top_iff (η : ℝ) {a b : EReal} (hab : a < b) : flat η a b = ⊤ ↔ (b = ⊤ ∧ 0 ≤ η) ∨ (a = ⊥ ∧ η ≤ 0) := by
  constructor
  · intro ht
    by_contra hcon
    push Not at hcon
    obtain ⟨h1, h2⟩ := hcon
    refine absurd ht (ne_of_lt ?_)
    have fin : ∀ S : Set ℝ, IntegrableOn (fun y => exp (η * y)) S → stretch a b ⊆ S → flat η a b < ⊤ := fun S hS hsub =>
      (lintegral_mono_set hsub).trans_lt hS.lintegral_lt_top
    by_cases hb : b = ⊤
    · have hη := h1 hb
      have ha : a ≠ ⊥ := fun ha => absurd (h2 ha) (not_lt.2 hη.le)
      obtain ⟨x, rfl⟩ : ∃ x : ℝ, a = x := ⟨_, (EReal.coe_toReal (hab.trans_le le_top).ne ha).symm⟩
      exact fin (Ioi x) (integrableOn_exp_mul_Ioi hη x) fun y hy => EReal.coe_lt_coe_iff.1 hy.1
    · obtain ⟨z, rfl⟩ : ∃ z : ℝ, b = z := ⟨_, (EReal.coe_toReal hb (bot_le.trans_lt hab).ne').symm⟩
      by_cases ha : a = ⊥
      · exact fin (Iic z) (integrableOn_exp_mul_Iic (h2 ha) z) fun y hy => (EReal.coe_lt_coe_iff.1 hy.2).le
      · obtain ⟨x, rfl⟩ : ∃ x : ℝ, a = x := ⟨_, (EReal.coe_toReal (hab.trans_le le_top).ne ha).symm⟩
        exact fin (Icc x z) (Continuous.integrableOn_Icc (by fun_prop)) fun y hy => ⟨(EReal.coe_lt_coe_iff.1 hy.1).le, (EReal.coe_lt_coe_iff.1 hy.2).le⟩
  · obtain ⟨x, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.1 hab
    have big : ∀ S : Set ℝ, MeasurableSet S → volume S = ⊤ → S ⊆ stretch a b → (∀ y ∈ S, exp (η * x) ≤ exp (η * y)) → flat η a b = ⊤ := fun S hS hv hsub hle => by
      refine top_unique ((le_of_eq ?_).trans ((setLIntegral_mono' hS fun y hy => ENNReal.ofReal_le_ofReal (hle y hy)).trans (lintegral_mono_set hsub)))
      rw [setLIntegral_const, hv, ENNReal.mul_top (by simp [exp_pos])]
    rintro (⟨rfl, hη⟩ | ⟨rfl, hη⟩)
    · exact big (Ioi x) measurableSet_Ioi Real.volume_Ioi (fun y hy => ⟨h1.trans (EReal.coe_lt_coe_iff.2 hy), EReal.coe_lt_top y⟩) fun y hy => exp_le_exp.2 (mul_le_mul_of_nonneg_left (le_of_lt hy) hη)
    · exact big (Iio x) measurableSet_Iio Real.volume_Iio (fun y hy => ⟨EReal.bot_lt_coe y, (EReal.coe_lt_coe_iff.2 hy).trans h2⟩) fun y hy => exp_le_exp.2 (mul_le_mul_of_nonpos_left (le_of_lt hy) hη)

/-- Where the mass is finite it is so a little to both sides. -/
lemma flat_near {η : ℝ} {a b : EReal} (hab : a < b) (h : flat η a b < ⊤) : ∃ ε, 0 < ε ∧ flat (η - ε) a b < ⊤ ∧ flat (η + ε) a b < ⊤ := by
  have key : ∀ η', flat η' a b < ⊤ ↔ (b = ⊤ → η' < 0) ∧ (a = ⊥ → 0 < η') := fun η' => by
    rw [lt_top_iff_ne_top, ne_eq, flat_top_iff η' hab]; push Not; rfl
  obtain ⟨h1, h2⟩ := (key η).1 h
  by_cases hη : η = 0
  · refine ⟨1, one_pos, (key _).2 ⟨fun hb => ?_, fun ha => ?_⟩, (key _).2 ⟨fun hb => ?_, fun ha => ?_⟩⟩
    · exact absurd (h1 hb) (by simp [hη])
    · exact absurd (h2 ha) (by simp [hη])
    · exact absurd (h1 hb) (by simp [hη])
    · exact absurd (h2 ha) (by simp [hη])
  · have p := abs_pos.2 hη
    have q1 := le_abs_self η; have q2 := neg_abs_le η
    refine ⟨|η| / 2, half_pos p, (key _).2 ⟨fun hb => ?_, fun ha => ?_⟩, (key _).2 ⟨fun hb => ?_, fun ha => ?_⟩⟩
    · linarith [h1 hb]
    · have := abs_of_pos (h2 ha); linarith [h2 ha]
    · have := abs_of_neg (h1 hb); linarith [h1 hb]
    · linarith [h2 ha]

/-- `v` going to 0 from above, and `η` to `η₀`. -/
abbrev toFlat (η : ℝ) : Filter (ℝ × ℝ) := 𝓝[>] 0 ×ˢ 𝓝 η

lemma toFlat_pos (η : ℝ) : ∀ᶠ q in toFlat η, 0 < q.1 := tendsto_fst.eventually self_mem_nhdsWithin

lemma weight_tends (η y : ℝ) : Tendsto (fun q : ℝ × ℝ => ENNReal.ofReal (exp (q.2 * y - q.1 * y ^ 2))) (toFlat η) (𝓝 (ENNReal.ofReal (exp (η * y)))) := by
  have c : Continuous fun q : ℝ × ℝ => ENNReal.ofReal (exp (q.2 * y - q.1 * y ^ 2)) := ENNReal.continuous_ofReal.comp (by fun_prop)
  have := c.tendsto (0, η)
  simp only [zero_mul, sub_zero] at this
  refine this.mono_left ?_
  rw [nhds_prod_eq]; exact Filter.prod_mono nhdsWithin_le_nhds le_rfl

/-- The masses come to that of `e^(ηy)` where it is finite. -/
lemma tilt_tends {η : ℝ} {a b : EReal} (h : flat η a b < ⊤) : Tendsto (fun q : ℝ × ℝ => tilt q.1 q.2 a b) (toFlat η) (𝓝 (flat η a b)) := by
  rcases lt_or_ge a b with hab | hab
  · obtain ⟨ε, e0, h1, h2⟩ := flat_near hab h
    refine tendsto_lintegral_filter_of_dominated_convergence (fun y => ENNReal.ofReal (exp ((η - ε) * y)) + ENNReal.ofReal (exp ((η + ε) * y))) (Eventually.of_forall fun q => by fun_prop) ?_ ?_ (Eventually.of_forall fun y => weight_tends η y)
    · have near : ∀ᶠ q : ℝ × ℝ in toFlat η, q.2 ∈ Icc (η - ε) (η + ε) := tendsto_snd.eventually (Icc_mem_nhds (by linarith) (by linarith))
      filter_upwards [toFlat_pos η, near] with q q0 hq
      refine Eventually.of_forall fun y => ?_
      have le : q.2 * y - q.1 * y ^ 2 ≤ q.2 * y := by nlinarith [sq_nonneg y]
      rcases le_total 0 y with hy | hy
      · exact (ENNReal.ofReal_le_ofReal (exp_le_exp.2 (le.trans (mul_le_mul_of_nonneg_right hq.2 hy)))).trans le_add_self
      · exact (ENNReal.ofReal_le_ofReal (exp_le_exp.2 (le.trans (mul_le_mul_of_nonpos_right hq.1 hy)))).trans le_self_add
    · rw [lintegral_add_left (by fun_prop)]
      exact (ENNReal.add_lt_top.2 ⟨h1, h2⟩).ne
  · have e : ∀ v η, tilt v η a b = 0 := fun v η => by
      have : stretch a b = ∅ := by ext y; simp only [stretch, mem_ofPred_eq, mem_empty_iff_false, iff_false, not_and, not_lt]; exact fun h1 => hab.trans h1.le
      simp [tilt, this]
    simp only [e, flat_eq]; exact tendsto_const_nhds

/-- And grow without a bound where it is infinite. -/
lemma tilt_grows {η : ℝ} {a b : EReal} (h : flat η a b = ⊤) : Tendsto (fun q : ℝ × ℝ => tilt q.1 q.2 a b) (toFlat η) (𝓝 ⊤) := by
  refine tendsto_order.2 ⟨fun N hN => ?_, fun N hN => absurd hN not_top_lt⟩
  set S : ℕ → Set ℝ := fun n => stretch a b ∩ Ioo (-(n : ℝ)) n
  have un : ⋃ n, S n = stretch a b := by
    rw [← inter_iUnion]
    refine inter_eq_left.2 fun y _ => ?_
    obtain ⟨n, hn⟩ := exists_nat_gt |y|
    exact mem_iUnion.2 ⟨n, abs_lt.1 hn⟩
  have dir : Directed (· ⊆ ·) S := (show Monotone S from fun n m hnm => inter_subset_inter_right _ (Ioo_subset_Ioo (neg_le_neg (Nat.cast_le.2 hnm)) (Nat.cast_le.2 hnm))).directed_le
  have : ⨆ n, ∫⁻ y in S n, ENNReal.ofReal (exp (η * y)) = ⊤ := by rw [← setLIntegral_iUnion_of_directed _ dir, un]; exact h
  obtain ⟨n, hn⟩ := lt_iSup_iff.1 (hN.trans_eq this.symm)
  have lim : Tendsto (fun q : ℝ × ℝ => ∫⁻ y in S n, ENNReal.ofReal (exp (q.2 * y - q.1 * y ^ 2))) (toFlat η) (𝓝 (∫⁻ y in S n, ENNReal.ofReal (exp (η * y)))) := by
    refine tendsto_lintegral_filter_of_dominated_convergence (fun _ => ENNReal.ofReal (exp ((|η| + 1) * n))) (Eventually.of_forall fun q => by fun_prop) ?_ ?_ (Eventually.of_forall fun y => weight_tends η y)
    · have near : ∀ᶠ q : ℝ × ℝ in toFlat η, q.2 ∈ Icc (η - 1) (η + 1) := tendsto_snd.eventually (Icc_mem_nhds (by linarith) (by linarith))
      filter_upwards [toFlat_pos η, near] with q q0 hq
      filter_upwards [ae_restrict_mem ((stretch_meas a b).inter measurableSet_Ioo)] with y hy
      refine ENNReal.ofReal_le_ofReal (exp_le_exp.2 ?_)
      have a1 : |q.2| ≤ |η| + 1 := abs_le.2 ⟨by linarith [hq.1, neg_abs_le η], by linarith [hq.2, le_abs_self η]⟩
      have a2 : |y| ≤ n := (abs_lt.2 hy.2).le
      have a3 : q.2 * y ≤ |q.2| * |y| := by rw [← abs_mul]; exact le_abs_self _
      have := mul_le_mul a1 a2 (abs_nonneg y) (by positivity)
      nlinarith [sq_nonneg y]
    · rw [setLIntegral_const]
      refine (ENNReal.mul_lt_top ENNReal.ofReal_lt_top ((measure_mono inter_subset_right).trans_lt ?_)).ne
      rw [Real.volume_Ioo]; exact ENNReal.ofReal_lt_top
  filter_upwards [lim.eventually_const_lt hn] with q hq
  exact hq.trans_le (lintegral_mono_set inter_subset_left)

/-! ## A row -/

/-- What a row adds under the law with the density in proportion to `e^(ηy - vy²)` in the window. -/
noncomputable def tiltRow (v η : ℝ) (row : LineRow) : ℝ :=
  row.n * ((match row.seen with
    | .at y => η * y - v * y ^ 2
    | .within a b => log (tilt v η a b).toReal) - log (tilt v η row.l row.r).toReal)

/-- That is the normal law with the spread `σ`, `v = 1 / (2σ²)`, and the mean `σ² η`. -/
lemma tiltRow_eq {row : LineRow} (h : row.Legal) {σ : ℝ} (hs : 0 < σ) (η : ℝ) : row.logLik (σ ^ 2 * η) σ = tiltRow (1 / (2 * σ ^ 2)) η row := by
  have v0 : 0 < 1 / (2 * σ ^ 2) := by positivity
  set C := exp (-(σ ^ 2 * η ^ 2 / 2)) / (σ * allArea)
  have A := allArea_pos
  have C0 : 0 < C := by positivity
  have d : ∀ y, normalDens (σ ^ 2 * η) σ y = C * exp (η * y - 1 / (2 * σ ^ 2) * y ^ 2) := fun y => by
    simp only [normalDens, bell, C]
    rw [div_mul_eq_mul_div, ← exp_add]; congr 2; field_simp; ring
  have c : ∀ a b : EReal, a < b → log (normalChance (σ ^ 2 * η) σ a b) = log C + log (tilt (1 / (2 * σ ^ 2)) η a b).toReal := fun a b hab => by
    have t : 0 < (tilt (1 / (2 * σ ^ 2)) η a b).toReal := ENNReal.toReal_pos (tilt_pos _ _ hab).ne' (tilt_lt_top v0 _ _ _).ne
    rw [← log_mul C0.ne' t.ne', chance_integral _ hs hab.le, tilt_real v0, ← integral_const_mul]
    simp only [d]
  have W := c _ _ (LineRow.window h)
  unfold LineRow.logLik tiltRow
  rw [W]
  cases hy : row.seen with
  | «at» y => simp only; rw [d, log_mul C0.ne' (exp_pos _).ne', log_exp]; ring
  | within a b =>
    have hab : a < b := by have := h.2; rw [hy] at this; exact this.2.1
    simp only; rw [c a b hab]; ring

open Classical in
/-- `L(η)` of Theorem 7a: what a row adds under the law with the density in proportion to `e^(ηy)` in the window. Where the window has no finite integral it is 0 for a range that has none either, that is (`flat_top_iff`) that goes on without an end on that side, and minus infinity for all other rows. -/
noncomputable def limitRow (η : ℝ) (row : LineRow) : EReal :=
  if flat η row.l row.r = ⊤ then
    match row.seen with
    | .at _ => ⊥
    | .within a b => if flat η a b = ⊤ then 0 else ⊥
  else ((row.n * ((match row.seen with
    | .at y => η * y
    | .within a b => log (flat η a b).toReal) - log (flat η row.l row.r).toReal) : ℝ) : EReal)

lemma limitRow_lt (η : ℝ) (row : LineRow) : limitRow η row < ⊤ := by
  unfold limitRow
  split_ifs
  · cases row.seen with
    | «at» y => exact bot_lt_top
    | within a b => simp only; split_ifs <;> simp
  · exact EReal.coe_lt_top _

/-- **Theorem 7a (c)** of ph_one_curve.rst, `L` for the rows with an open window: for a range without an end above it is 0 for `η ≥ 0` and minus infinity for `η < 0`, for one without an end below the mirror image, and for an exact failure and a range with two finite ends minus infinity. -/
theorem limit_open {row : LineRow} (h : row.Legal) (hl : row.l = ⊥) (hr : row.r = ⊤) (η : ℝ) :
    (∀ a : ℝ, row.seen = .within a ⊤ → limitRow η row = if 0 ≤ η then 0 else ⊥) ∧ (∀ b : ℝ, row.seen = .within ⊥ b → limitRow η row = if η ≤ 0 then 0 else ⊥) ∧
      (∀ y, row.seen = .at y → limitRow η row = ⊥) ∧ ∀ a b : ℝ, row.seen = .within a b → limitRow η row = ⊥ := by
  have W : flat η row.l row.r = ⊤ := by rw [hl, hr, flat_top_iff η bot_lt_top]; rcases le_total 0 η with h | h <;> simp [h]
  refine ⟨fun a ha => ?_, fun b hb => ?_, fun y hy => ?_, fun a b hab => ?_⟩ <;> unfold limitRow <;> rw [ite_eq_left W]
  · simp only [ha, flat_top_iff η (EReal.coe_lt_top a), true_and, EReal.coe_ne_bot, false_and, or_false]
  · simp only [hb, flat_top_iff η (EReal.bot_lt_coe b), true_and, EReal.coe_ne_top, false_and, false_or]
  · simp only [hy]
  · have hlt : (a : EReal) < b := by have := h.2; rw [hab] at this; exact this.2.1
    simp only [hab, flat_top_iff η hlt, EReal.coe_ne_top, EReal.coe_ne_bot, false_and, or_false, ite_false]

lemma logMass_tends {η : ℝ} {a b : EReal} (hab : a < b) (h : flat η a b < ⊤) : Tendsto (fun q : ℝ × ℝ => log (tilt q.1 q.2 a b).toReal) (toFlat η) (𝓝 (log (flat η a b).toReal)) := by
  have p : 0 < flat η a b := by rw [flat_eq]; exact tilt_pos _ _ hab
  exact ((ENNReal.tendsto_toReal h.ne).comp (tilt_tends h)).log (ENNReal.toReal_pos p.ne' h.ne).ne'

lemma logMass_grows {η : ℝ} {a b : EReal} (h : flat η a b = ⊤) : Tendsto (fun q : ℝ × ℝ => (tilt q.1 q.2 a b).toReal) (toFlat η) atTop := by
  refine tendsto_atTop.2 fun M => ?_
  filter_upwards [(tilt_grows h).eventually_const_lt (ENNReal.ofReal_lt_top (r := M)), toFlat_pos η] with q hq q0
  exact (ENNReal.ofReal_le_iff_le_toReal (tilt_lt_top q0 _ _ _).ne).1 hq.le

/-- Where the window has a finite integral the row comes to `L(η)`. -/
lemma row_tends {row : LineRow} (h : row.Legal) {η : ℝ} (hW : flat η row.l row.r < ⊤) :
    ∃ x : ℝ, limitRow η row = x ∧ Tendsto (fun q : ℝ × ℝ => tiltRow q.1 q.2 row) (toFlat η) (𝓝 x) := by
  refine ⟨_, by unfold limitRow; rw [ite_eq_right hW.ne], ?_⟩
  refine Tendsto.const_mul _ (Tendsto.sub ?_ (logMass_tends (LineRow.window h) hW))
  cases hy : row.seen with
  | «at» y =>
    have c : Continuous fun q : ℝ × ℝ => q.2 * y - q.1 * y ^ 2 := by fun_prop
    have := c.tendsto (0, η)
    simp only [zero_mul, sub_zero] at this
    refine this.mono_left ?_
    rw [nhds_prod_eq]; exact Filter.prod_mono nhdsWithin_le_nhds le_rfl
  | within a b =>
    have := h.2; rw [hy] at this
    exact logMass_tends this.2.1 ((flat_mono η this.1 this.2.2).trans_lt hW)

/-- Where neither the window has one nor the range, and where the window has none and the range has, or the row is an exact failure. -/
lemma row_falls {row : LineRow} (h : row.Legal) {η : ℝ} (hW : flat η row.l row.r = ⊤) (hno : ∀ a b, row.seen = .within a b → flat η a b < ⊤) :
    Tendsto (fun q : ℝ × ℝ => tiltRow q.1 q.2 row) (toFlat η) atBot := by
  have w := tendsto_neg_atTop_atBot.comp (tendsto_log_atTop.comp (logMass_grows hW))
  refine Tendsto.const_mul_atBot h.1 ?_
  simp only [sub_eq_add_neg]
  cases hy : row.seen with
  | «at» y =>
    have c : Continuous fun q : ℝ × ℝ => q.2 * y + -(q.1 * y ^ 2) := by fun_prop
    have := c.tendsto (0, η)
    refine (this.mono_left ?_).add_atBot w
    rw [nhds_prod_eq]; exact Filter.prod_mono nhdsWithin_le_nhds le_rfl
  | within a b =>
    have := h.2; rw [hy] at this
    exact (logMass_tends this.2.1 (hno a b hy)).add_atBot w

/-- A range adds at most 0. -/
lemma tiltRow_nonpos {row : LineRow} (h : row.Legal) {a b : EReal} (hy : row.seen = .within a b) {v : ℝ} (hv : 0 < v) (η : ℝ) : tiltRow v η row ≤ 0 := by
  have h2 := h.2; rw [hy] at h2
  unfold tiltRow; simp only [hy]
  refine mul_nonpos_of_nonneg_of_nonpos h.1.le (sub_nonpos.2 (log_le_log (ENNReal.toReal_pos (tilt_pos _ _ h2.2.1).ne' (tilt_lt_top hv _ _ _).ne) ?_))
  exact ENNReal.toReal_mono (tilt_lt_top hv _ _ _).ne (tilt_mono _ _ h2.1 h2.2.2)

/-- As `v → 0` and `η → η₀` a row is at last below each number above `L(η₀)`, in any window. -/
lemma row_up {row : LineRow} (h : row.Legal) {η c : ℝ} (hc : limitRow η row < c) : ∀ᶠ q in toFlat η, tiltRow q.1 q.2 row ≤ c := by
  by_cases hW : flat η row.l row.r = ⊤
  · by_cases hno : ∀ a b, row.seen = .within a b → flat η a b < ⊤
    · exact (row_falls h hW hno).eventually_le_atBot c
    · push Not at hno
      obtain ⟨a, b, hy, ht⟩ := hno
      have e : limitRow η row = 0 := by unfold limitRow; simp only [hW, hy, top_unique ht, ite_true]
      rw [e] at hc
      have hc : 0 < c := by exact_mod_cast hc
      filter_upwards [toFlat_pos η] with q q0 using (tiltRow_nonpos h hy q0 _).trans hc.le
  · obtain ⟨x, e, t⟩ := row_tends h (lt_top_iff_ne_top.2 hW)
    rw [e] at hc
    exact t.eventually_le_const (by exact_mod_cast hc)

/-- And, in a window with an end, above each number below it. -/
lemma row_low {row : LineRow} (h : row.Legal) (ho : ¬(row.l = ⊥ ∧ row.r = ⊤)) {η c : ℝ} (hc : (c : EReal) < limitRow η row) : ∀ᶠ q in toFlat η, c ≤ tiltRow q.1 q.2 row := by
  by_cases hW : flat η row.l row.r = ⊤
  · cases hy : row.seen with
    | «at» y => unfold limitRow at hc; simp only [hW, hy, ite_true] at hc; exact absurd hc not_lt_bot
    | within a b =>
      unfold limitRow at hc; simp only [hW, hy, ite_true] at hc
      split_ifs at hc with hab
      swap
      · exact absurd hc not_lt_bot
      have hc : c < 0 := by exact_mod_cast hc
      have h2 := h.2; rw [hy] at h2
      obtain ⟨la, ab, br⟩ := h2
      -- what the range leaves out has a finite integral
      have f1 : flat η row.l a < ⊤ := by
        rcases la.lt_or_eq with hl | hl
        · refine lt_top_iff_ne_top.2 fun ht => ?_
          rcases (flat_top_iff η hl).1 ht with ⟨rfl, -⟩ | ⟨hl0, h0⟩
          · exact absurd ab not_top_lt
          · rcases (flat_top_iff η ab).1 hab with ⟨rfl, -⟩ | ⟨rfl, -⟩
            · exact ho ⟨hl0, top_unique br⟩
            · exact absurd hl not_lt_bot
        · rw [flat_empty η hl.ge]; exact ENNReal.zero_lt_top
      have f2 : flat η b row.r < ⊤ := by
        rcases br.lt_or_eq with hr | hr
        · refine lt_top_iff_ne_top.2 fun ht => ?_
          rcases (flat_top_iff η hr).1 ht with ⟨hr0, h0⟩ | ⟨rfl, -⟩
          · rcases (flat_top_iff η ab).1 hab with ⟨rfl, -⟩ | ⟨rfl, -⟩
            · exact absurd hr not_top_lt
            · exact ho ⟨le_bot_iff.1 la, hr0⟩
          · exact absurd ab not_lt_bot
        · rw [flat_empty η hr.ge]; exact ENNReal.zero_lt_top
      have t1 := (ENNReal.tendsto_toReal f1.ne).comp (tilt_tends f1)
      have t2 := (ENNReal.tendsto_toReal f2.ne).comp (tilt_tends f2)
      have t3 := (t1.add t2).div_atTop (logMass_grows hW)
      have t4 : Tendsto (fun q : ℝ × ℝ => row.n * log (1 - ((tilt q.1 q.2 row.l a).toReal + (tilt q.1 q.2 b row.r).toReal) / (tilt q.1 q.2 row.l row.r).toReal)) (toFlat η) (𝓝 (row.n * log (1 - 0))) :=
        ((tendsto_const_nhds.sub t3).log (by norm_num)).const_mul _
      rw [sub_zero, log_one, mul_zero] at t4
      filter_upwards [t4.eventually_const_le hc, toFlat_pos η] with q hq q0
      refine hq.trans (le_of_eq ?_)
      have lt := fun a b => (tilt_lt_top q0 q.2 a b).ne
      have W0 := ENNReal.toReal_pos (tilt_pos q.1 q.2 (LineRow.window h)).ne' (lt _ _)
      have R0 := ENNReal.toReal_pos (tilt_pos q.1 q.2 ab).ne' (lt _ _)
      have e : (tilt q.1 q.2 row.l row.r).toReal = (tilt q.1 q.2 row.l a).toReal + ((tilt q.1 q.2 a b).toReal + (tilt q.1 q.2 b row.r).toReal) := by
        rw [tilt_parts _ _ la (ab.le.trans br), tilt_parts _ _ ab.le br, ENNReal.toReal_add (lt _ _) (ENNReal.add_ne_top.2 ⟨lt _ _, lt _ _⟩), ENNReal.toReal_add (lt _ _) (lt _ _)]
      unfold tiltRow; simp only [hy]
      rw [← log_div R0.ne' W0.ne']
      congr 2
      rw [eq_div_iff W0.ne', sub_mul, div_mul_cancel₀ _ W0.ne', one_mul]; linarith
  · obtain ⟨x, e, t⟩ := row_tends h (lt_top_iff_ne_top.2 hW)
    rw [e] at hc
    exact t.eventually_const_le (by exact_mod_cast hc)

/-! ## A row that is lost -/

/-- What is known has, in the direction `e`, a piece of the window of the length `δ` after it. With `h = e η - 2B` large it has a small part of the window. -/
lemma lost_in (row : LineRow) (h : row.Legal) {e δ B : ℝ} (he : e = 1 ∨ e = -1) (hδ : 0 < δ) (hB : 0 ≤ B) (S : Set ℝ)
    (hin : ∀ y ∈ S, ∀ u ∈ Ioc 0 δ, y + e * u ∈ stretch row.l row.r ∧ e * (2 * y + e * u) ≤ 2 * B)
    (hy : ∀ y, row.seen = .at y → y ∈ S) (hab : ∀ a b, row.seen = .within a b → stretch a b ⊆ S) (c : ℝ) :
    ∃ T, ∀ v ∈ Ioc (0 : ℝ) 1, ∀ η, T ≤ e * η → tiltRow v η row ≤ c := by
  have e2 : e ^ 2 = 1 := by rcases he with rfl | rfl <;> norm_num
  have hn := h.1
  refine ⟨2 * B + 2 / δ * (|c| / row.n + |log (δ / 2)|), fun v hv η hη => ?_⟩
  set k := e * η - 2 * B with hk
  have k0 : 2 / δ * (|c| / row.n + |log (δ / 2)|) ≤ k := by linarith
  have k1 : 0 ≤ k := le_trans (by positivity) k0
  have kd : |c| / row.n + |log (δ / 2)| ≤ k * (δ / 2) := by
    have := mul_le_mul_of_nonneg_right k0 (half_pos hδ).le
    refine le_trans (le_of_eq ?_) this; field_simp
  have cn : -(|c| / row.n) * row.n ≤ c := by rw [neg_mul, div_mul_cancel₀ _ hn.ne']; exact neg_abs_le c
  have I := weight_integrable hv.1 η
  have W := LineRow.window h
  have W0 : 0 < (tilt v η row.l row.r).toReal := ENNReal.toReal_pos (tilt_pos _ _ W).ne' (tilt_lt_top hv.1 _ _ _).ne
  -- the weight rises along the direction
  have rise : ∀ y ∈ S, ∀ u ∈ Ioc 0 δ, exp (η * y - v * y ^ 2) * exp (k * u) ≤ exp (η * (y + e * u) - v * (y + e * u) ^ 2) := fun y hy' u hu => by
    rw [← exp_add]
    refine exp_le_exp.2 ?_
    have b := (hin y hy' u hu).2
    have b' : v * (e * (2 * y + e * u)) ≤ 2 * B := by
      rcases le_total 0 (e * (2 * y + e * u)) with h0 | h0
      · nlinarith [mul_le_mul_of_nonneg_right hv.2 h0]
      · nlinarith [mul_nonneg hv.1.le (neg_nonneg.2 h0)]
    have : η * (y + e * u) - v * (y + e * u) ^ 2 = η * y - v * y ^ 2 + u * (e * η - v * (e * (2 * y + e * u))) - v * u ^ 2 * (e ^ 2 - e ^ 2) := by ring
    rw [this, sub_self, mul_zero, sub_zero]
    have := mul_le_mul_of_nonneg_left (show k ≤ e * η - v * (e * (2 * y + e * u)) by linarith) hu.1.le
    linarith
  unfold tiltRow
  cases hseen : row.seen with
  | «at» y =>
    have low : exp (η * y - v * y ^ 2) * exp (k * (δ / 2)) * (δ / 2) ≤ (tilt v η row.l row.r).toReal := by
      rw [tilt_real hv.1, ← integral_from (stretch row.l row.r) y he]
      have cst : ∫ u in Ioo (δ / 2) δ, exp (η * y - v * y ^ 2) * exp (k * (δ / 2)) = exp (η * y - v * y ^ 2) * exp (k * (δ / 2)) * (δ / 2) := by
        rw [setIntegral_const, measureReal_def, Real.volume_Ioo, ENNReal.toReal_ofReal (by linarith), smul_eq_mul]; ring
      rw [← cst]
      have pos : ∀ u ∈ Ioo (δ / 2) δ, u ∈ Ioc 0 δ := fun u hu => ⟨by linarith [hu.1], hu.2.le⟩
      refine (setIntegral_mono_on (integrableOn_const (by simp)) (integrable_from y he I) measurableSet_Ioo fun u hu => ?_).trans
        (setIntegral_mono_set (integrable_from y he I) (Eventually.of_forall fun u => (exp_pos _).le) (Eventually.of_forall fun u hu => (hin y (hy y hseen) u (pos u hu)).1))
      refine le_trans (mul_le_mul_of_nonneg_left (exp_le_exp.2 (mul_le_mul_of_nonneg_left hu.1.le k1)) (exp_pos _).le) (rise y (hy y hseen) u (pos u hu))
    have := log_le_log (by positivity) low
    rw [log_mul (by positivity) (by positivity), log_mul (exp_pos _).ne' (exp_pos _).ne', log_exp, log_exp] at this
    have a := neg_abs_le (log (δ / 2))
    simp only
    refine le_trans ?_ cn
    rw [mul_comm]
    exact mul_le_mul_of_nonneg_right (by linarith) hn.le
  | within a b =>
    have hlt : a < b := by have := h.2; rw [hseen] at this; exact this.2.1
    have low : (tilt v η a b).toReal * exp (k * δ) ≤ (tilt v η row.l row.r).toReal := by
      rw [tilt_real hv.1, tilt_real hv.1, ← integral_mul_const]
      have sh := (measurePreserving_add_right volume (e * δ)).setIntegral_preimage_emb (measurableEmbedding_addRight (e * δ)) (fun y => exp (η * y - v * y ^ 2)) (stretch row.l row.r)
      rw [← sh]
      have I' : Integrable fun y => exp (η * (y + e * δ) - v * (y + e * δ) ^ 2) := I.comp_add_right (e * δ)
      exact (setIntegral_mono_on (I.mul_const _).integrableOn I'.integrableOn (stretch_meas a b) fun y hy' => rise y (hab a b hseen hy') δ ⟨hδ, le_rfl⟩).trans
        (setIntegral_mono_set I'.integrableOn (Eventually.of_forall fun u => (exp_pos _).le) (Eventually.of_forall fun y hy' => (hin y (hab a b hseen hy') δ ⟨hδ, le_rfl⟩).1))
    have R0 : 0 < (tilt v η a b).toReal := ENNReal.toReal_pos (tilt_pos _ _ hlt).ne' (tilt_lt_top hv.1 _ _ _).ne
    have := log_le_log (by positivity) low
    rw [log_mul R0.ne' (exp_pos _).ne', log_exp] at this
    have a := abs_nonneg (log (δ / 2))
    have kk : k * (δ / 2) ≤ k * δ := mul_le_mul_of_nonneg_left (by linarith) k1
    simp only
    refine le_trans ?_ cn
    rw [mul_comm]
    exact mul_le_mul_of_nonneg_right (by linarith) hn.le

/-- A row that ends inside its window goes to minus infinity as `η → ∞`, and one that starts inside as `η → -∞`, for all `v` up to 1 at once. -/
lemma row_lost {row : LineRow} (h : row.Legal) (hw : Within row) (c : ℝ) :
    (row.EndsInside → ∃ T, ∀ v ∈ Ioc (0 : ℝ) 1, ∀ η, T ≤ η → tiltRow v η row ≤ c) ∧ (row.StartsInside → ∃ T, ∀ v ∈ Ioc (0 : ℝ) 1, ∀ η, η ≤ -T → tiltRow v η row ≤ c) := by
  have hlr := LineRow.window h
  constructor
  · intro hin
    -- the end of what is known, and a place after it in the window
    obtain ⟨b, hb, hlb, hbr, hS⟩ : ∃ b : ℝ, (∀ y, row.seen = .at y → y ≤ b) ∧ (∀ y : ℝ, (∃ z, row.seen = .at z ∧ y = z) ∨ (∃ a' b', row.seen = .within a' b' ∧ y ∈ stretch a' b') → row.l < y) ∧ (b : EReal) < row.r ∧
        ∀ a' b', row.seen = .within a' b' → ∀ y ∈ stretch a' b', y ≤ b := by
      obtain ⟨seen, l, r, n⟩ := row
      obtain ⟨-, h⟩ := h
      cases seen with
      | «at» y => exact ⟨y, fun z hz => by cases hz; exact le_rfl, fun z hz => by rcases hz with ⟨w, hw', rfl⟩ | ⟨_, _, hw', _⟩ <;> cases hw'; exact h.1, hw y rfl, fun _ _ hz => by cases hz⟩
      | within a b =>
        obtain ⟨b, rfl⟩ : ∃ z : ℝ, b = z := ⟨_, (EReal.coe_toReal ((show b < r from hin).trans_le le_top).ne (bot_le.trans_lt h.2.1).ne').symm⟩
        exact ⟨b, fun z hz => by (cases hz), fun z hz => by rcases hz with ⟨_, hw', _⟩ | ⟨_, _, hw', hz⟩ <;> cases hw'; exact h.1.trans_lt hz.1, hin, fun a' b' hz y hy => by cases hz; exact (EReal.coe_lt_coe_iff.1 hy.2).le⟩
    obtain ⟨x, hx1, hx2⟩ := EReal.lt_iff_exists_real_btwn.1 hbr
    have hx1 : b < x := by exact_mod_cast hx1
    obtain ⟨T, hT⟩ := lost_in row h (e := 1) (δ := x - b) (B := |x|) (Or.inl rfl) (by linarith) (abs_nonneg x) {y | y ≤ b ∧ row.l < (y : EReal)}
      (fun y hy u hu => ⟨⟨hy.2.trans (EReal.coe_lt_coe_iff.2 (by linarith [hu.1])), (EReal.coe_le_coe_iff.2 (by linarith [hu.2, hy.1])).trans_lt hx2⟩, by linarith [hu.1, hu.2, hy.1, le_abs_self x]⟩)
      (fun y hy => ⟨hb y hy, hlb y (Or.inl ⟨y, hy, rfl⟩)⟩) (fun a' b' hab y hy => ⟨hS a' b' hab y hy, hlb y (Or.inr ⟨a', b', hab, hy⟩)⟩) c
    exact ⟨T, fun v hv η hη => hT v hv η (by linarith)⟩
  · intro hin
    obtain ⟨b, hb, hlb, hbr, hS⟩ : ∃ b : ℝ, (∀ y, row.seen = .at y → b ≤ y) ∧ (∀ y : ℝ, (∃ z, row.seen = .at z ∧ y = z) ∨ (∃ a' b', row.seen = .within a' b' ∧ y ∈ stretch a' b') → (y : EReal) < row.r) ∧ row.l < (b : EReal) ∧
        ∀ a' b', row.seen = .within a' b' → ∀ y ∈ stretch a' b', b ≤ y := by
      obtain ⟨seen, l, r, n⟩ := row
      obtain ⟨-, h⟩ := h
      cases seen with
      | «at» y => exact ⟨y, fun z hz => by cases hz; exact le_rfl, fun z hz => by rcases hz with ⟨w, hw', rfl⟩ | ⟨_, _, hw', _⟩ <;> cases hw'; exact hw y rfl, h.1, fun _ _ hz => by cases hz⟩
      | within a b =>
        obtain ⟨a, rfl⟩ : ∃ z : ℝ, a = z := ⟨_, (EReal.coe_toReal (h.2.1.trans_le le_top).ne (bot_le.trans_lt (show l < a from hin)).ne').symm⟩
        exact ⟨a, fun z hz => by (cases hz), fun z hz => by rcases hz with ⟨_, hw', _⟩ | ⟨_, _, hw', hz⟩ <;> cases hw'; exact hz.2.trans_le h.2.2, hin, fun a' b' hz y hy => by cases hz; exact (EReal.coe_lt_coe_iff.1 hy.1).le⟩
    obtain ⟨x, hx1, hx2⟩ := EReal.lt_iff_exists_real_btwn.1 hbr
    have hx2 : x < b := by exact_mod_cast hx2
    obtain ⟨T, hT⟩ := lost_in row h (e := -1) (δ := b - x) (B := |x|) (Or.inr rfl) (by linarith) (abs_nonneg x) {y | b ≤ y ∧ (y : EReal) < row.r}
      (fun y hy u hu => ⟨⟨hx1.trans_le (EReal.coe_le_coe_iff.2 (by linarith [hu.2, hy.1])), (EReal.coe_lt_coe_iff.2 (by linarith [hu.1] : y + -1 * u < y)).trans hy.2⟩, by linarith [hu.1, hu.2, hy.1, neg_abs_le x]⟩)
      (fun y hy => ⟨hb y hy, hlb y (Or.inl ⟨y, hy, rfl⟩)⟩) (fun a' b' hab y hy => ⟨hS a' b' hab y hy, hlb y (Or.inr ⟨a', b', hab, hy⟩)⟩) c
    exact ⟨T, fun v hv η hη => hT v hv η (by linarith)⟩

end Surpyval.PhOneCurveNormalTilt

#print axioms Surpyval.PhOneCurveNormalTilt.flat_top_iff
#print axioms Surpyval.PhOneCurveNormalTilt.limit_open
#print axioms Surpyval.PhOneCurveNormalTilt.row_lost
