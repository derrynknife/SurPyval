import SurpyvalProofs.MeasureOffsetMomentsWindow
import SurpyvalProofs.MeasureOffsetMomentsSkew

/-!
# Two laws by their densities in a window: which has the higher next moment

For the sections of `docs/proofs/moments_offset_windows.rst` on one window with an end. A law is given by a density `w` on the window `(a, b]`, up to a factor: `lawBy w a b`, with the moments
`momentBy w k a b`. A Weibull given a window is one of them, by definition. `Begins w r u a b` says that the density is 0 up to `u` and above 0 after it, that `r` is the slope of its log there,
and that the first three moments are finite.

* `turns_of_slopes`: let the first law begin no later than the second. If the difference of their distribution functions takes turns at `k` points from below 0, then `r₁ - r₂` takes turns at `k`
  points after both have begun, from above 0. This is the step that the proofs of Theorems 3 and 6 to 9 share.
* `next_order`: so if the first `m` moments are the same and `r₁ - r₂` does not take turns at `m + 1` points from above 0, the next moment of the first law is the lower, for `m = 0` and `2`, or the
  higher, for `m = 1`. `mean_order`, `var_order` and `skew_order` are these three.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.MeasureOffsetMomentsDensity

open MeasureOffsetMomentsTurns MeasureOffsetMomentsSlopes MeasureOffsetMomentsLaw MeasureOffsetMomentsPlace MeasureOffsetMomentsSkew MeasureOffsetMomentsWindow

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## A slope and the ends -/

/-- If `f` has at the left end a limit that is 0 or has the other sign than `f` at the first point, and goes to 0 at the right end, the slope takes turns at one point more, from the same sign. -/
theorem slope_turns_ends {σ : ℝ} {k : ℕ} {f f' : ℝ → ℝ} {I : Set ℝ} (hI : I.OrdConnected) (hd : ∀ x ∈ I, HasDerivAt f (f' x) x) {l r : Filter ℝ} [l.NeBot] [r.NeBot]
    (hl : ∀ z ∈ I, ∀ᶠ x in l, x ∈ I ∧ x < z) (hr : ∀ z ∈ I, ∀ᶠ x in r, x ∈ I ∧ z < x) {L : ℝ} (h0 : Tendsto f l (𝓝 L)) (hL : σ * L ≤ 0) (h1 : Tendsto f r (𝓝 0))
    (h : TurnsFrom σ (k + 1) f I) : TurnsFrom σ (k + 2) f' I := by
  obtain ⟨z, hz, h'⟩ := h
  have a := h' 0 (by omega)
  simp only [pow_zero, mul_one] at a
  have t : Tendsto (fun x => σ * f x) l (𝓝 (σ * L)) := h0.const_mul σ
  obtain ⟨x, ⟨hx, hxz⟩, hx0⟩ := ((hl _ a.1).and (t.eventually (gt_mem_nhds (hL.trans_lt a.2)))).exists
  obtain ⟨w, b1, b2, b3, b4⟩ := slope_in_between hI hd hx a.1 hxz (s := σ) hx0
  obtain ⟨y, hy, hy'⟩ := slope_turns_right (I := I ∩ Ici (z 0)) (hI.inter ordConnected_Ici) (fun x hx => hd x hx.1)
    (fun u hu => by filter_upwards [hr u hu.1] with x hx using ⟨⟨hx.1, le_of_lt (lt_of_le_of_lt hu.2 hx.2)⟩, hx.2⟩) h1 (⟨z, hz, fun i hi => ⟨⟨(h' i hi).1, by
    rcases Nat.eq_zero_or_pos i with rfl | q
    · exact mem_Ici.mpr le_rfl
    · exact mem_Ici.mpr (hz 0 i q hi).le⟩, (h' i hi).2⟩⟩ : TurnsFrom σ (k + 1) f (I ∩ Ici (z 0)))
  exact turns_cons (σ := σ) (x := w) hy (fun i hi => ⟨(hy' i hi).1.1, (hy' i hi).2⟩) b1 b4 fun hk => b3.trans_le (hy' 0 hk).1.2

/-! ## A law by its density -/

/-- The mean of `x ^ k` under the law on `(a, b]` whose density goes as `w`. -/
noncomputable def momentBy (w : ℝ → ℝ) (k : ℕ) (a : WithBot ℝ) (b : WithTop ℝ) : ℝ := (∫ x in span a b, x ^ k * w x) / ∫ x in span a b, w x

/-- The law on `(a, b]` whose density goes as `w`. -/
noncomputable def lawBy (w : ℝ → ℝ) (a : WithBot ℝ) (b : WithTop ℝ) : Measure ℝ := ProbabilityTheory.cond (volume.withDensity fun x => ENNReal.ofReal (w x)) (span a b)

/-- A Weibull with an offset given the window is one of these. -/
lemma weibull_by (γ α β : ℝ) (a : WithBot ℝ) (b : WithTop ℝ) : lawGiven γ α β a b = lawBy (offsetDens γ α β) a b ∧ ∀ k, momentGiven γ α β k a b = momentBy (offsetDens γ α β) k a b :=
  ⟨rfl, fun _ => rfl⟩

/-- The ages after `u` and before the end. -/
def openWindow (u : WithBot ℝ) (b : WithTop ℝ) : Set ℝ := {x | u < (x : WithBot ℝ) ∧ (x : WithTop ℝ) < b}

/-- The density `w` on `(a, b]` is 0 up to `u` and above 0 after it, `r` is the slope of its log there, and its first three moments are finite. -/
structure Begins (w r : ℝ → ℝ) (u a : WithBot ℝ) (b : WithTop ℝ) : Prop where
  meas : Measurable w
  from_start : a ≤ u
  some : (openWindow u b).Nonempty
  early : ∀ x ∈ span a b, (x : WithBot ℝ) ≤ u → w x = 0
  pos : ∀ x ∈ span u b, 0 < w x
  slope : ∀ x ∈ openWindow u b, HasDerivAt w (r x * w x) x
  finite : ∀ k ≤ 3, IntegrableOn (fun x => x ^ k * w x) (span a b)

lemma after_connected {u : WithBot ℝ} {b : WithTop ℝ} : (openWindow u b).OrdConnected :=
  ⟨fun _ hx _ hy _ hz => ⟨hx.1.trans_le (WithBot.coe_le_coe.mpr hz.1), (WithTop.coe_le_coe.mpr hz.2).trans_lt hy.2⟩⟩

lemma after_open {u : WithBot ℝ} {b : WithTop ℝ} : IsOpen (openWindow u b) := by
  have h1 : IsOpen {x : ℝ | u < x} := by
    induction u using WithBot.recBotCoe with
    | bot => simp [WithBot.bot_lt_coe]
    | coe a => simp only [WithBot.coe_lt_coe]; exact isOpen_Ioi
  have h2 : IsOpen {x : ℝ | (x : WithTop ℝ) < b} := by
    induction b using WithTop.recTopCoe with
    | top => simp [WithTop.coe_lt_top]
    | coe b => simp only [WithTop.coe_lt_coe]; exact isOpen_Iio
  exact h1.inter h2

lemma after_sub {u a : WithBot ℝ} {b : WithTop ℝ} (h : a ≤ u) : openWindow u b ⊆ span a b := fun _ hx => ⟨h.trans_lt hx.1, hx.2.le⟩

section One

variable {w r : ℝ → ℝ} {u a : WithBot ℝ} {b : WithTop ℝ}

lemma Begins.nonneg (F : Begins w r u a b) : ∀ x ∈ span a b, 0 ≤ w x := fun x hx => by
  rcases le_or_gt (x : WithBot ℝ) u with h | h
  · exact (F.early x hx h).ge
  · exact (F.pos x ⟨h, hx.2⟩).le

lemma Begins.int (F : Begins w r u a b) : IntegrableOn w (span a b) := by simpa using F.finite 0 (by norm_num)

/-- More mass up to a later age. -/
lemma Begins.more (F : Begins w r u a b) {x : ℝ} (hs : ∃ y ∈ openWindow u b, y < x) : 0 < ∫ y in span a b ∩ Iic x, w y := by
  have m := (span_meas a b).inter (measurableSet_Iic (a := x))
  have i := F.int.mono_set (inter_subset_left (t := Iic x))
  rw [setIntegral_pos_iff_support_of_nonneg_ae ((ae_restrict_iff' m).mpr (Eventually.of_forall fun y hy => F.nonneg y hy.1)) i]
  obtain ⟨y, hy, hyx⟩ := hs
  have o : IsOpen (openWindow u b ∩ Iio x) := after_open.inter isOpen_Iio
  refine (o.measure_pos volume ⟨y, hy, hyx⟩).trans_le (measure_mono fun z hz => ⟨(F.pos z ⟨hz.1.1, hz.1.2.le⟩).ne', after_sub F.from_start hz.1, mem_Iic.mpr (le_of_lt (mem_Iio.mp hz.2))⟩)

lemma Begins.mass (F : Begins w r u a b) : 0 < ∫ y in span a b, w y := by
  obtain ⟨y, hy⟩ := F.some
  obtain ⟨x, h1, h2⟩ : ∃ x : ℝ, y < x ∧ (x : WithTop ℝ) < b := by
    obtain ⟨d, d1, d2⟩ := exists_between hy.2
    lift d to ℝ using (d2.trans_le le_top).ne
    exact ⟨d, WithTop.coe_lt_coe.mp d1, d2⟩
  refine (F.more ⟨y, hy, h1⟩).trans_le ?_
  exact setIntegral_mono_set F.int ((ae_restrict_iff' (span_meas a b)).mpr (Eventually.of_forall fun y hy => F.nonneg y hy)) (Eventually.of_forall fun _ h => h.1)

lemma Begins.measure (F : Begins w r u a b) {S : Set ℝ} (hS : MeasurableSet S) (hs : S ⊆ span a b) :
    (volume.withDensity fun x => ENNReal.ofReal (w x)) S = ENNReal.ofReal (∫ x in S, w x) := by
  rw [withDensity_apply _ hS, ofReal_integral_eq_lintegral_ofReal (F.int.mono_set hs) ((ae_restrict_iff' hS).mpr (Eventually.of_forall fun x hx => F.nonneg x (hs hx)))]

theorem Begins.probability (F : Begins w r u a b) : IsProbabilityMeasure (lawBy w a b) := by
  have e := F.measure (span_meas a b) subset_rfl
  exact cond_isProbabilityMeasure_of_finite (by rw [e]; exact (ENNReal.ofReal_pos.mpr F.mass).ne') (by rw [e]; exact ENNReal.ofReal_ne_top)

/-- The chance of a set. -/
lemma Begins.real (F : Begins w r u a b) {T : Set ℝ} (hT : MeasurableSet T) : (lawBy w a b).real T = (∫ x in span a b ∩ T, w x) / ∫ x in span a b, w x := by
  have m := (span_meas a b).inter hT
  rw [lawBy, Measure.real, cond_apply (span_meas a b), F.measure (span_meas a b) subset_rfl, F.measure m inter_subset_left, ENNReal.toReal_mul, ENNReal.toReal_inv,
    ENNReal.toReal_ofReal F.mass.le, ENNReal.toReal_ofReal (setIntegral_nonneg m fun x hx => F.nonneg x hx.1)]
  ring

/-- **The moments are those of the law**, and finite. -/
theorem Begins.moment (F : Begins w r u a b) (k : ℕ) : momentBy w k a b = ∫ x, x ^ k ∂lawBy w a b := by
  have m : Measurable fun x => ENNReal.ofReal (w x) := F.meas.ennreal_ofReal
  have e : ∫ x in span a b, x ^ k ∂(volume.withDensity fun x => ENNReal.ofReal (w x)) = ∫ x in span a b, x ^ k * w x := by
    rw [restrict_withDensity (span_meas a b), integral_withDensity_eq_integral_toReal_smul m (Eventually.of_forall fun x => ENNReal.ofReal_lt_top)]
    refine setIntegral_congr_fun (span_meas a b) fun x hx => ?_
    simp only [smul_eq_mul]
    rw [ENNReal.toReal_ofReal (F.nonneg x hx), mul_comm]
  rw [lawBy, ProbabilityTheory.cond, integral_smul_measure, e, F.measure (span_meas a b) subset_rfl, ENNReal.toReal_inv, ENNReal.toReal_ofReal F.mass.le, momentBy, smul_eq_mul]
  ring

lemma Begins.moment_finite (F : Begins w r u a b) {k : ℕ} (hk : k ≤ 3) : Integrable (fun x : ℝ => x ^ k) (lawBy w a b) := by
  have m : Measurable fun x => ENNReal.ofReal (w x) := F.meas.ennreal_ofReal
  rw [lawBy, ProbabilityTheory.cond]
  refine Integrable.smul_measure ?_ (ENNReal.inv_ne_top.mpr (by rw [F.measure (span_meas a b) subset_rfl]; exact (ENNReal.ofReal_pos.mpr F.mass).ne'))
  rw [restrict_withDensity (span_meas a b), integrable_withDensity_iff_integrable_smul' m (Eventually.of_forall fun x => ENNReal.ofReal_lt_top)]
  refine (F.finite k hk).congr ((ae_restrict_iff' (span_meas a b)).mpr (Eventually.of_forall fun x hx => ?_))
  simp only [smul_eq_mul]
  rw [ENNReal.toReal_ofReal (F.nonneg x hx), mul_comm]

lemma Begins.continuous (F : Begins w r u a b) : Continuous (cdf (lawBy w a b)) := by
  have := F.probability
  have ac : lawBy w a b ≪ volume := (cond_absolutelyContinuous (μ := volume.withDensity fun x => ENNReal.ofReal (w x)) (s := span a b)).trans (withDensity_absolutelyContinuous _ _)
  exact cdf_of_no_atoms _ fun x => ac (Real.volume_singleton (a := x))

/-- Up to `u` the distribution function is 0, from the end on it is 1, and after `u` above 0. -/
lemma Begins.dist_zero (F : Begins w r u a b) {x : ℝ} (hx : (x : WithBot ℝ) ≤ u) : cdf (lawBy w a b) x = 0 := by
  have := F.probability
  have z : EqOn w (fun _ => 0) (span a b ∩ Iic x) := fun y (hy : y ∈ span a b ∩ Iic x) => F.early y hy.1 ((WithBot.coe_le_coe.mpr (mem_Iic.mp hy.2)).trans hx)
  rw [cdf_eq_real, F.real measurableSet_Iic, setIntegral_congr_fun ((span_meas a b).inter measurableSet_Iic) z]
  simp

lemma Begins.dist_one (F : Begins w r u a b) {x : ℝ} (hx : b ≤ x) : cdf (lawBy w a b) x = 1 := by
  have := F.probability
  have z : span a b ⊆ Iic x := fun y (hy : y ∈ span a b) => WithTop.coe_le_coe.mp (hy.2.trans hx)
  rw [cdf_eq_real, F.real measurableSet_Iic, inter_eq_left.mpr z, div_self F.mass.ne']

lemma Begins.dist_pos (F : Begins w r u a b) {x : ℝ} (hx : u < (x : WithBot ℝ)) : 0 < cdf (lawBy w a b) x := by
  have := F.probability
  rw [cdf_eq_real, F.real measurableSet_Iic]
  refine div_pos (F.more ?_) F.mass
  obtain ⟨y, hy⟩ := F.some
  induction u using WithBot.recBotCoe with
  | bot => exact ⟨min y (x - 1), ⟨WithBot.bot_lt_coe _, (WithTop.coe_le_coe.mpr (min_le_left _ _)).trans_lt hy.2⟩, (min_le_right _ _).trans_lt (by linarith)⟩
  | coe u =>
    have h1 := WithBot.coe_lt_coe.mp hx
    have h2 := WithBot.coe_lt_coe.mp hy.1
    obtain ⟨z, z1, z2⟩ := exists_between (lt_min h1 h2)
    exact ⟨z, ⟨WithBot.coe_lt_coe.mpr z1, (WithTop.coe_lt_coe.mpr (z2.trans_le (min_le_right _ _))).trans hy.2⟩, z2.trans_le (min_le_left _ _)⟩

/-- After `u` the slope of the distribution function is the density over its mass. -/
lemma Begins.dist_slope (F : Begins w r u a b) {x : ℝ} (hx : x ∈ openWindow u b) : HasDerivAt (cdf (lawBy w a b)) (w x / ∫ y in span a b, w y) x := by
  have := F.probability
  have near := after_open.mem_nhds hx
  obtain ⟨y, hyx, hy⟩ : ∃ y < x, y ∈ openWindow u b := by
    have h : ∀ᶠ y in 𝓝[<] x, y ∈ openWindow u b := mem_nhdsWithin_of_mem_nhds near
    obtain ⟨y, h1, h2⟩ := (h.and (self_mem_nhdsWithin : Iio x ∈ 𝓝[<] x)).exists
    exact ⟨y, h2, h1⟩
  have sub : ∀ {z}, z ∈ openWindow u b → Ioc y z ⊆ span a b := fun {z} hz v hv => after_sub F.from_start (after_connected.out hy hz ⟨hv.1.le, hv.2⟩)
  have c : ContinuousAt w x := (F.slope x hx).continuousAt
  have d := intervalIntegral.integral_hasDerivAt_right (a := y) ((intervalIntegrable_iff_integrableOn_Ioc_of_le hyx.le).mpr (F.int.mono_set (sub hx)))
    F.meas.stronglyMeasurable.stronglyMeasurableAtFilter c
  refine ((d.div_const (∫ y in span a b, w y)).const_add (cdf (lawBy w a b) y)).congr_of_eventuallyEq ?_
  filter_upwards [near, lt_mem_nhds hyx] with z hz hyz
  have e := F.real (measurableSet_Ioc (a := y) (b := z))
  rw [inter_eq_right.mpr (sub hz)] at e
  rw [intervalIntegral.integral_of_le hyz.le, ← e, cdf_eq_real, cdf_eq_real, ← Iic_union_Ioc_eq_Iic hyz.le,
    measureReal_union (Iic_disjoint_Ioc le_rfl) measurableSet_Ioc]

end One

/-! ## Two laws -/

section Two

variable {w₁ r₁ w₂ r₂ : ℝ → ℝ} {u₁ a₁ a₂ : WithBot ℝ} {u₂ : ℝ} {b : WithTop ℝ}

/-- **From the distribution functions to the slopes of the logs of the densities**, for two laws of which the first begins no later. -/
theorem turns_of_slopes (F : Begins w₁ r₁ u₁ a₁ b) (G : Begins w₂ r₂ u₂ a₂ b) (hu : u₁ ≤ (u₂ : WithBot ℝ)) {k : ℕ}
    (h : TurnsFrom (-1) (k + 1) (distGap (lawBy w₁ a₁ b) (lawBy w₂ a₂ b)) univ) : TurnsFrom 1 (k + 1) (fun x => r₁ x - r₂ x) (openWindow u₂ b) := by
  have p1 := F.probability
  have p2 := G.probability
  have m1 := F.mass
  have m2 := G.mass
  have sub : openWindow (u₂ : WithBot ℝ) b ⊆ openWindow u₁ b := fun x hx => ⟨hu.trans_lt hx.1, hx.2⟩
  have early : ∀ x ≤ u₂, 0 ≤ distGap (lawBy w₁ a₁ b) (lawBy w₂ a₂ b) x := fun x hx => by
    rw [distGap, G.dist_zero (WithBot.coe_le_coe.mpr hx), sub_zero]; exact cdf_nonneg _ x
  have inner : TurnsFrom (-1) (k + 1) (distGap (lawBy w₁ a₁ b) (lawBy w₂ a₂ b)) (openWindow u₂ b) := by
    obtain ⟨z, hz, q⟩ := h
    have z0 : u₂ < z 0 := by
      by_contra r
      have := early _ (not_lt.mp r)
      have := (q 0 (by omega)).2
      simp only [pow_zero, mul_one] at this; linarith
    refine ⟨z, hz, fun i hi => ⟨⟨?_, not_le.mp fun r => ?_⟩, (q i hi).2⟩⟩
    · rcases Nat.eq_zero_or_pos i with rfl | r
      · exact WithBot.coe_lt_coe.mpr z0
      · exact WithBot.coe_lt_coe.mpr (z0.trans (hz 0 i r hi))
    · have := (q i hi).2
      rw [distGap, F.dist_one r, G.dist_one r, sub_self, mul_zero] at this
      exact lt_irrefl _ this
  have cont := distGap_cont F.continuous G.continuous
  have hl : ∀ z ∈ openWindow (u₂ : WithBot ℝ) b, ∀ᶠ x in 𝓝[>] u₂, x ∈ openWindow (u₂ : WithBot ℝ) b ∧ x < z := fun z hz => by
    filter_upwards [Ioo_mem_nhdsGT (WithBot.coe_lt_coe.mp hz.1)] with x hx
    exact ⟨⟨WithBot.coe_lt_coe.mpr hx.1, (WithTop.coe_lt_coe.mpr hx.2).trans hz.2⟩, hx.2⟩
  obtain ⟨r, r0, hr, tr⟩ : ∃ r : Filter ℝ, r.NeBot ∧ (∀ z ∈ openWindow (u₂ : WithBot ℝ) b, ∀ᶠ x in r, x ∈ openWindow (u₂ : WithBot ℝ) b ∧ z < x) ∧
      Tendsto (distGap (lawBy w₁ a₁ b) (lawBy w₂ a₂ b)) r (𝓝 0) := by
    induction b using WithTop.recTopCoe with
    | top =>
      refine ⟨atTop, inferInstance, fun z hz => ?_, ?_⟩
      · filter_upwards [eventually_gt_atTop z] with x hx
        exact ⟨⟨hz.1.trans (WithBot.coe_lt_coe.mpr hx), WithTop.coe_lt_top x⟩, hx⟩
      · have := (tendsto_cdf_atTop (lawBy w₁ a₁ ⊤)).sub (tendsto_cdf_atTop (lawBy w₂ a₂ ⊤))
        rw [sub_self] at this; exact this
    | coe b =>
      refine ⟨𝓝[<] b, inferInstance, fun z hz => ?_, ?_⟩
      · filter_upwards [Ioo_mem_nhdsLT (WithTop.coe_lt_coe.mp hz.2)] with x hx
        exact ⟨⟨hz.1.trans (WithBot.coe_lt_coe.mpr hx.1), WithTop.coe_lt_coe.mpr hx.2⟩, hx.1⟩
      · have c := cont.tendsto b
        rw [show distGap (lawBy w₁ a₁ b) (lawBy w₂ a₂ b) b = 0 by rw [distGap, F.dist_one le_rfl, G.dist_one le_rfl, sub_self]] at c
        exact c.mono_left nhdsWithin_le_nhds
  have D := slope_turns_ends after_connected (fun x hx => (F.dist_slope (sub hx)).sub (G.dist_slope hx)) hl hr ((cont.tendsto u₂).mono_left nhdsWithin_le_nhds)
    (by linarith [early u₂ le_rfl]) tr inner
  have L : TurnsFrom (-1) (k + 2) (fun x => log (w₁ x) - log (w₂ x) + (log (∫ y in span a₂ b, w₂ y) - log (∫ y in span a₁ b, w₁ y))) (openWindow u₂ b) := D.congr_sign fun x hx τ q => by
    have q1 := F.pos x ⟨(sub hx).1, hx.2.le⟩
    have q2 := G.pos x ⟨hx.1, hx.2.le⟩
    have := log_sign (div_pos q1 m1) (div_pos q2 m2) τ q
    rw [log_div q1.ne' m1.ne', log_div q2.ne' m2.ne'] at this
    convert this using 2; ring
  have S := slope_turns (f' := fun x => r₁ x - r₂ x) after_connected (fun x hx => by
    have q1 := F.pos x ⟨(sub hx).1, hx.2.le⟩
    have q2 := G.pos x ⟨hx.1, hx.2.le⟩
    refine ((((F.slope x (sub hx)).log q1.ne').sub ((G.slope x hx).log q2.ne')).add_const _).congr_deriv ?_
    rw [mul_div_cancel_right₀ _ q1.ne', mul_div_cancel_right₀ _ q2.ne']) L
  rwa [neg_neg] at S

/-- Two laws are not the same if the slopes of the logs of their densities are not. -/
lemma not_same (F : Begins w₁ r₁ u₁ a₁ b) (G : Begins w₂ r₂ u₂ a₂ b) (hu : u₁ ≤ (u₂ : WithBot ℝ)) (h : ∃ x ∈ openWindow (u₂ : WithBot ℝ) b, r₁ x ≠ r₂ x) :
    cdf (lawBy w₁ a₁ b) ≠ cdf (lawBy w₂ a₂ b) := fun e => by
  obtain ⟨x, hx, hn⟩ := h
  have sub : ∀ y ∈ openWindow (u₂ : WithBot ℝ) b, y ∈ openWindow u₁ b := fun y hy => ⟨hu.trans_lt hy.1, hy.2⟩
  have same : ∀ y ∈ openWindow (u₂ : WithBot ℝ) b, w₁ y / (∫ y in span a₁ b, w₁ y) = w₂ y / ∫ y in span a₂ b, w₂ y := fun y hy =>
    (F.dist_slope (sub y hy)).unique (e ▸ G.dist_slope hy)
  have d1 := (F.slope x (sub x hx)).div_const (∫ y in span a₁ b, w₁ y)
  have d2 := (G.slope x hx).div_const (∫ y in span a₂ b, w₂ y)
  have k := d1.unique (d2.congr_of_eventuallyEq (by filter_upwards [after_open.mem_nhds hx] with y hy using same y hy))
  rw [mul_div_assoc, mul_div_assoc, same x hx] at k
  exact hn (mul_right_cancel₀ (div_pos (G.pos x ⟨hx.1, hx.2.le⟩) G.mass).ne' k)

/-- And if the first begins earlier. -/
lemma not_same_start (F : Begins w₁ r₁ u₁ a₁ b) (G : Begins w₂ r₂ u₂ a₂ b) (hu : u₁ < (u₂ : WithBot ℝ)) : cdf (lawBy w₁ a₁ b) ≠ cdf (lawBy w₂ a₂ b) := fun e => by
  have a := F.dist_pos hu
  rw [e, G.dist_zero le_rfl] at a
  exact lt_irrefl _ a

/-- **The order of the next moment.** Let the first law begin no later, let the moments up to `m` be the same and the laws not. If the difference of the slopes does not take turns at `m + 1`
points from above 0, the difference of the next moments has the sign of `(-1) ^ (m + 1)`. -/
theorem next_order (F : Begins w₁ r₁ u₁ a₁ b) (G : Begins w₂ r₂ u₂ a₂ b) (hu : u₁ ≤ (u₂ : WithBot ℝ)) {m : ℕ} (hm : m + 1 ≤ 3)
    (he : ∀ k ≤ m, 1 ≤ k → momentBy w₁ k a₁ b = momentBy w₂ k a₂ b) (hne : cdf (lawBy w₁ a₁ b) ≠ cdf (lawBy w₂ a₂ b))
    (hN : ¬TurnsFrom 1 (m + 1) (fun x => r₁ x - r₂ x) (openWindow u₂ b)) : 0 < (-1) ^ (m + 1) * (momentBy w₁ (m + 1) a₁ b - momentBy w₂ (m + 1) a₂ b) := by
  have p1 := F.probability
  have p2 := G.probability
  have no : ¬TurnsFrom (-1) (m + 1) (distGap (lawBy w₁ a₁ b) (lawBy w₂ a₂ b)) univ := fun q => hN (turns_of_slopes F G hu q)
  have e : ∀ k ≤ m, ∫ x, x ^ k ∂lawBy w₁ a₁ b = ∫ x, x ^ k ∂lawBy w₂ a₂ b := fun k hk => by
    rcases Nat.eq_zero_or_pos k with rfl | k0
    · simp
    · rw [← F.moment, ← G.moment, he k hk k0]
  have t := (takesTurns_iff.mp (same_moments_turns F.continuous G.continuous hne (F.moment_finite (by omega)) (G.moment_finite (by omega)) e)).resolve_right no
  rw [F.moment, G.moment]
  refine next_moment F.continuous G.continuous (F.moment_finite hm) (G.moment_finite hm) e (fun q => ?_) t
  rcases takesTurns_iff.mp q with q | q
  · exact no q.drop
  · exact no (q.take (by omega))

/-! ## The mean, the variance and the skewness -/

lemma Begins.mean (F : Begins w₁ r₁ u₁ a₁ b) : meanOf (lawBy w₁ a₁ b) = momentBy w₁ 1 a₁ b := by rw [F.moment, meanOf]; simp

lemma Begins.var (F : Begins w₁ r₁ u₁ a₁ b) : varOf (lawBy w₁ a₁ b) = momentBy w₁ 2 a₁ b - momentBy w₁ 1 a₁ b ^ 2 := by
  have := F.probability
  rw [var_by_moments (F.moment_finite (by norm_num)), F.mean, F.moment 2]

lemma Begins.skew (F : Begins w₁ r₁ u₁ a₁ b) : skewOf (lawBy w₁ a₁ b) = skewBy (momentBy w₁ 1 a₁ b) (momentBy w₁ 2 a₁ b) (momentBy w₁ 3 a₁ b) := by
  have := F.probability
  rw [skewOf, third_by_moments (F.moment_finite le_rfl), F.var, F.mean, F.moment 2, F.moment 3, skewBy]

/-- **Of two laws of which the ratio of the first to the second falls the first has the lower mean.** -/
theorem mean_order (F : Begins w₁ r₁ u₁ a₁ b) (G : Begins w₂ r₂ u₂ a₂ b) (hu : u₁ ≤ (u₂ : WithBot ℝ)) (hne : cdf (lawBy w₁ a₁ b) ≠ cdf (lawBy w₂ a₂ b))
    (hN : ∀ x ∈ openWindow (u₂ : WithBot ℝ) b, r₁ x ≤ r₂ x) : meanOf (lawBy w₁ a₁ b) < meanOf (lawBy w₂ a₂ b) := by
  have := next_order F G hu (m := 0) (by norm_num) (fun k h1 h2 => by omega) hne fun ⟨z, _, h⟩ => by
    obtain ⟨h1, h2⟩ := h 0 (by norm_num)
    simp only [pow_zero, mul_one, one_mul] at h2; linarith [hN _ h1]
  rw [F.mean, G.mean]; norm_num at this; exact this

/-- **Two laws with the same mean**: the first has the higher variance if the difference of the slopes does not go from above 0 to below. -/
theorem var_order (F : Begins w₁ r₁ u₁ a₁ b) (G : Begins w₂ r₂ u₂ a₂ b) (hu : u₁ ≤ (u₂ : WithBot ℝ)) (hne : cdf (lawBy w₁ a₁ b) ≠ cdf (lawBy w₂ a₂ b))
    (e : meanOf (lawBy w₁ a₁ b) = meanOf (lawBy w₂ a₂ b)) (hN : ¬TurnsFrom 1 2 (fun x => r₁ x - r₂ x) (openWindow u₂ b)) : varOf (lawBy w₂ a₂ b) < varOf (lawBy w₁ a₁ b) := by
  rw [F.mean, G.mean] at e
  have := next_order F G hu (m := 1) (by norm_num) (fun k h1 h2 => by interval_cases k; exact e) hne hN
  rw [F.var, G.var, e]; norm_num at this; linarith

/-- **Two laws with the same mean and variance**: the first has the lower skewness if the difference of the slopes does not take turns at three points from above 0. -/
theorem skew_order (F : Begins w₁ r₁ u₁ a₁ b) (G : Begins w₂ r₂ u₂ a₂ b) (hu : u₁ ≤ (u₂ : WithBot ℝ)) (hne : cdf (lawBy w₁ a₁ b) ≠ cdf (lawBy w₂ a₂ b))
    (e1 : meanOf (lawBy w₁ a₁ b) = meanOf (lawBy w₂ a₂ b)) (e2 : varOf (lawBy w₁ a₁ b) = varOf (lawBy w₂ a₂ b)) (hv : 0 < varOf (lawBy w₁ a₁ b))
    (hN : ¬TurnsFrom 1 3 (fun x => r₁ x - r₂ x) (openWindow u₂ b)) : skewOf (lawBy w₁ a₁ b) < skewOf (lawBy w₂ a₂ b) := by
  rw [F.var] at hv
  rw [F.mean, G.mean] at e1
  rw [F.var, G.var, e1] at e2
  have e2 : momentBy w₁ 2 a₁ b = momentBy w₂ 2 a₂ b := by linarith
  have := next_order F G hu (m := 2) (by norm_num) (fun k h1 h2 => by interval_cases k; exacts [e1, e2]) hne hN
  rw [F.skew, G.skew, e1, e2, skewBy, skewBy]
  rw [e1, e2] at hv
  refine div_lt_div_of_pos_right ?_ (pow_pos (sqrt_pos.mpr hv) 3)
  norm_num at this; linarith

end Two

/-! ## Inside the window -/

section Inside

variable {w r : ℝ → ℝ} {u a : WithBot ℝ} {b : WithTop ℝ}

lemma Begins.no_atom (F : Begins w r u a b) (x : ℝ) : lawBy w a b {x} = 0 := by
  have p := F.probability
  have := (cdf (lawBy w a b)).measure_singleton x
  rwa [measure_cdf, (monotone_cdf _).continuousWithinAt_Iio_iff_leftLim_eq.mp F.continuous.continuousAt.continuousWithinAt, sub_self, ENNReal.ofReal_zero] at this

/-- The law is on the ages after `u` and before the end. -/
lemma Begins.inside (F : Begins w r u a b) : ∀ᵐ x ∂lawBy w a b, x ∈ openWindow u b := by
  have p := F.probability
  have h1 : ∀ᵐ x : ℝ ∂lawBy w a b, u < (x : WithBot ℝ) := by
    induction u using WithBot.recBotCoe with
    | bot => exact Eventually.of_forall fun x => WithBot.bot_lt_coe x
    | coe u =>
      have z : lawBy w a b (Iic u) = 0 := by
        have := F.dist_zero (x := u) le_rfl
        rwa [cdf_eq_real, measureReal_eq_zero_iff] at this
      filter_upwards [compl_mem_ae_iff.mpr z] with x hx using WithBot.coe_lt_coe.mpr (not_le.mp hx)
  have h2 : ∀ᵐ x : ℝ ∂lawBy w a b, (x : WithTop ℝ) < b := by
    induction b using WithTop.recTopCoe with
    | top => exact Eventually.of_forall fun x => WithTop.coe_lt_top x
    | coe b =>
      have z : lawBy w a b (Ioi b) = 0 := by
        have := F.dist_one (x := b) le_rfl
        rw [cdf_eq_real] at this
        have k := probReal_compl_eq_one_sub (μ := lawBy w a b) (measurableSet_Iic (a := b))
        rw [this, sub_self, compl_Iic, measureReal_eq_zero_iff] at k
        exact k
      filter_upwards [compl_mem_ae_iff.mpr z, compl_mem_ae_iff.mpr (F.no_atom b)] with x hx hx' using WithTop.coe_lt_coe.mpr (lt_of_le_of_ne (not_lt.mp hx) hx')
  filter_upwards [h1, h2] with x k1 k2 using ⟨k1, k2⟩
/-- The mean of something that is above 0 after `u`, but for one age at which it is 0, is above 0. -/
lemma Begins.mean_pos_but (F : Begins w r u a b) {f : ℝ → ℝ} {d : ℝ} (hf : ∀ x ∈ openWindow u b, 0 ≤ f x ∧ (x ≠ d → 0 < f x)) (i : Integrable f (lawBy w a b)) : 0 < ∫ x, f x ∂lawBy w a b := by
  have p := F.probability
  refine lt_of_le_of_ne (integral_nonneg_of_ae (F.inside.mono fun x hx => (hf x hx).1)) fun q => ?_
  have z := (integral_eq_zero_iff_of_nonneg_ae (F.inside.mono fun x hx => (hf x hx).1) i).mp q.symm
  obtain ⟨x, ⟨h1, h2⟩, h3⟩ := ((F.inside.and z).and (compl_mem_ae_iff.mpr (F.no_atom d))).exists
  exact ((hf x h1).2 h3).ne' h2

/-- The mean of something that is above 0 after `u` is above 0. -/
lemma Begins.mean_pos (F : Begins w r u a b) {f : ℝ → ℝ} (hf : ∀ x ∈ openWindow u b, 0 < f x) (i : Integrable f (lawBy w a b)) : 0 < ∫ x, f x ∂lawBy w a b :=
  F.mean_pos_but (d := 0) (fun x hx => ⟨(hf x hx).le, fun _ => hf x hx⟩) i

/-- The mean is inside the window, after `u`. -/
lemma Begins.mean_inside (F : Begins w r u a b) : meanOf (lawBy w a b) ∈ openWindow u b := by
  have p := F.probability
  have i : Integrable (fun x : ℝ => x) (lawBy w a b) := by simpa using F.moment_finite (k := 1) (by norm_num)
  constructor
  · induction u using WithBot.recBotCoe with
    | bot => exact WithBot.bot_lt_coe _
    | coe u =>
      have := F.mean_pos (f := fun x => x - u) (fun x hx => sub_pos.mpr (WithBot.coe_lt_coe.mp hx.1)) (i.sub (integrable_const u))
      rw [integral_sub i (integrable_const u)] at this
      simp only [integral_const, probReal_univ, one_smul] at this
      exact WithBot.coe_lt_coe.mpr (sub_pos.mp this)
  · induction b using WithTop.recTopCoe with
    | top => exact WithTop.coe_lt_top _
    | coe b =>
      have := F.mean_pos (f := fun x => b - x) (fun x hx => sub_pos.mpr (WithTop.coe_lt_coe.mp hx.2)) ((integrable_const b).sub i)
      rw [integral_sub (integrable_const b) i] at this
      simp only [integral_const, probReal_univ, one_smul] at this
      exact WithTop.coe_lt_coe.mpr (sub_pos.mp this)

/-- The variance is above 0. -/
lemma Begins.var_pos (F : Begins w r u a b) : 0 < varOf (lawBy w a b) := by
  have p := F.probability
  have i1 : Integrable (fun x : ℝ => x) (lawBy w a b) := by simpa using F.moment_finite (k := 1) (by norm_num)
  have i2 := F.moment_finite (k := 2) (by norm_num)
  have e : ∀ m x : ℝ, (x - m) ^ 2 = x ^ 2 - 2 * m * x + m ^ 2 := fun m x => by ring
  have i : ∀ m : ℝ, Integrable (fun x : ℝ => (x - m) ^ 2) (lawBy w a b) := fun m => by
    simp only [e]; exact (i2.sub (i1.const_mul _)).add (integrable_const _)
  refine lt_of_le_of_ne (integral_nonneg fun x => sq_nonneg _) fun q => ?_
  have z := (integral_eq_zero_iff_of_nonneg (fun x => sq_nonneg _) (i _)).mp q.symm
  have all : ∀ᵐ x ∂lawBy w a b, x = meanOf (lawBy w a b) := z.mono fun x hx => by
    simpa [sub_eq_zero] using hx
  obtain ⟨x, h1, h2⟩ := (all.and (compl_mem_ae_iff.mpr (F.no_atom (meanOf (lawBy w a b))))).exists
  exact h2 h1

end Inside

end Surpyval.MeasureOffsetMomentsDensity

#print axioms Surpyval.MeasureOffsetMomentsDensity.turns_of_slopes
#print axioms Surpyval.MeasureOffsetMomentsDensity.next_order
#print axioms Surpyval.MeasureOffsetMomentsDensity.mean_order
#print axioms Surpyval.MeasureOffsetMomentsDensity.var_order
#print axioms Surpyval.MeasureOffsetMomentsDensity.skew_order
