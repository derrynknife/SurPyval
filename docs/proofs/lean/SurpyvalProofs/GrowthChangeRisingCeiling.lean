import SurpyvalProofs.GrowthChangeRisingBest

/-!
# A change at a time in `YamadaDelayedS` and `RayleighDefects`: Theorem 15b

Theorem 15b of `docs/proofs/growth.rst`: `growth_rising_concave` is its (1), `growth_rising_split` its (2) and `growth_rising_ceiling` its (3). `slopeR` is the slope of `P` in `r`, and `meanK r σ` the mean of `z ^ K` that the rate expects; `growth_rising_slope_between` are the bounds of the slope over a range of `p`.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.GrowthChangeRisingCeiling

open GrowthRates GrowthMeans GrowthChangeModel GrowthChangeBest GrowthChangeRising GrowthChangeRisingBest

variable {ι : Type*} [Fintype ι] {D : OneSystem ι}

/-! ## The mean of `z ^ K` -/

/-- The times on the clock from `σ` to 1, each with the weight `z`. -/
noncomputable def clockM (σ : ℝ) : Measure ℝ := (volume.restrict (Ioc σ 1)).withDensity fun v => ENNReal.ofReal v

/-- The mean of `z ^ K` that the rate expects. -/
noncomputable def meanK (K : ℕ) (r σ : ℝ) : ℝ := (∫ v in σ..1, v ^ K * wv K r v) / Zz K r σ

section
variable {σ : ℝ} (h0 : 0 ≤ σ) (h1 : σ < 1)
include h0 h1

lemma clock_integral (f : ℝ → ℝ) : ∫ v, f v ∂(clockM σ) = ∫ v in σ..1, v * f v := by
  unfold clockM
  rw [integral_withDensity_eq_integral_toReal_smul (ENNReal.measurable_ofReal : Measurable fun v : ℝ => ENNReal.ofReal v) (Eventually.of_forall fun z => ENNReal.ofReal_lt_top), intervalIntegral.integral_of_le h1.le]
  refine setIntegral_congr_fun measurableSet_Ioc fun v hv => ?_
  simp only [smul_eq_mul]
  rw [ENNReal.toReal_ofReal (h0.trans hv.1.le)]

lemma clock_int {f : ℝ → ℝ} (hf : Continuous f) : Integrable f (clockM σ) := by
  unfold clockM
  rw [integrable_withDensity_iff_integrable_smul' (ENNReal.measurable_ofReal : Measurable fun v : ℝ => ENNReal.ofReal v) (Eventually.of_forall fun z => ENNReal.ofReal_lt_top)]
  have c : Continuous fun v : ℝ => (ENNReal.ofReal v).toReal • f v := by
    have : (fun v : ℝ => (ENNReal.ofReal v).toReal • f v) = fun v => max v 0 * f v := by funext v; rw [ENNReal.toReal_ofReal', smul_eq_mul]
    rw [this]; fun_prop
  exact (c.integrableOn_Icc (a := σ) (b := 1)).mono_set Ioc_subset_Icc_self

lemma clock_dm (K : ℕ) : Dm (fun v => -v ^ K) (clockM σ) = univ := by
  have : integrableExpSet (fun v => -v ^ K) (clockM σ) = univ := eq_univ_of_forall fun t => clock_int h0 h1 (by fun_prop)
  unfold Dm; rw [this, interior_univ]

lemma clock_null {S : Set ℝ} (hS : clockM σ Sᶜ = 0) (hm : MeasurableSet S) : ∀ᵐ v ∂(volume.restrict (Ioc σ 1)), v ∈ S := by
  unfold clockM at hS
  rw [withDensity_apply _ hm.compl, Measure.restrict_restrict hm.compl, lintegral_eq_zero_iff (ENNReal.measurable_ofReal : Measurable fun v : ℝ => ENNReal.ofReal v)] at hS
  rw [ae_restrict_iff' measurableSet_Ioc]
  rw [Filter.EventuallyEq, ae_restrict_iff' (hm.compl.inter measurableSet_Ioc)] at hS
  filter_upwards [hS] with v hv hi
  by_contra n
  have := hv ⟨n, hi⟩
  simp only [Pi.zero_apply, ENNReal.ofReal_eq_zero] at this
  exact absurd (h0.trans_lt hi.1) (not_lt.2 this)

lemma clock_ne : clockM σ ≠ 0 := by
  intro e
  have a := clock_null h0 h1 (S := ∅) (by rw [e]; rfl) MeasurableSet.empty
  rw [ae_restrict_iff' measurableSet_Ioc] at a
  have b : volume (Ioc σ 1) = 0 := measure_mono_null (fun v hv => show ¬(v ∈ Ioc σ 1 → v ∈ (∅ : Set ℝ)) from fun k => k hv) a
  rw [Real.volume_Ioc, ENNReal.ofReal_eq_zero] at b
  linarith

lemma clock_spread {K : ℕ} (hK : 1 ≤ K) (c : ℝ) : ¬∀ᵐ v ∂(clockM σ), -v ^ K = c := by
  intro e
  have cl : IsClosed {v : ℝ | -v ^ K = c} := isClosed_eq (by fun_prop) continuous_const
  have a := clock_null h0 h1 (S := {v | -v ^ K = c}) e cl.measurableSet
  -- two times at which it is not the same
  have b : ∀ v ∈ Ioo σ 1, -v ^ K = c := by
    intro v hv
    by_contra n
    have o : IsOpen ({v : ℝ | -v ^ K = c}ᶜ ∩ Ioo σ 1) := cl.isOpen_compl.inter isOpen_Ioo
    have p := o.measure_pos volume ⟨v, n, hv⟩
    rw [ae_restrict_iff' measurableSet_Ioc] at a
    refine absurd (measure_mono_null (fun w hw => ?_) a) p.ne'
    exact fun k => hw.1 (k ⟨hw.2.1, hw.2.2.le⟩)
  have x := b ((2 * σ + 1) / 3) ⟨by linarith, by linarith⟩
  have y := b ((σ + 2) / 3) ⟨by linarith, by linarith⟩
  have := pow_lt_pow_left₀ (show (2 * σ + 1) / 3 < (σ + 2) / 3 by linarith) (by linarith) (by omega : K ≠ 0)
  linarith

lemma clock_it (K : ℕ) (r : ℝ) : it (fun v => -v ^ K) (clockM σ) r = Zz K r σ ∧ mn (fun v => -v ^ K) (clockM σ) r = -meanK K r σ := by
  have a : it (fun v => -v ^ K) (clockM σ) r = Zz K r σ := by
    unfold it Zz; rw [clock_integral h0 h1]; exact intervalIntegral.integral_congr fun v _ => by simp only [wv]; ring_nf
  refine ⟨a, ?_⟩
  unfold mn meanK
  rw [a, clock_integral h0 h1, ← neg_div, ← intervalIntegral.integral_neg]
  congr 1; exact intervalIntegral.integral_congr fun v _ => by simp only [wv]; ring_nf

/-- The slope of the log of what is expected, in `r`. -/
lemma logZ_slope (K : ℕ) (r : ℝ) : HasDerivAt (fun r => log (Zz K r σ)) (-meanK K r σ) r := by
  have d := (growth_log_slopes (z := fun v => -v ^ K) (μ := clockM σ) (s := r) (by rw [clock_dm h0 h1]; trivial)).1
  rw [(clock_it h0 h1 K r).2] at d
  have e : lg (fun v => -v ^ K) (clockM σ) = fun r => log (Zz K r σ) := by funext r; unfold lg; rw [(clock_it h0 h1 K r).1]
  rwa [e] at d

/-- The mean of `z ^ K` falls as `r` grows. -/
lemma mean_falls {K : ℕ} (hK : 1 ≤ K) : StrictAnti fun r => meanK K r σ := fun a b hab => by
  have m := mn_strictMono (z := fun v => -v ^ K) (μ := clockM σ) (clock_ne h0 h1) (clock_spread h0 h1 hK) (by rw [clock_dm h0 h1]; trivial : a ∈ _) (by rw [clock_dm h0 h1]; trivial : b ∈ _) hab
  rw [(clock_it h0 h1 K a).2, (clock_it h0 h1 K b).2] at m
  show meanK K b σ < meanK K a σ
  linarith

/-- At `r = 0`: `2 (1 - σ ^ (K + 2)) / ((K + 2) (1 - σ ^ 2))`. -/
lemma mean_flat (K : ℕ) : meanK K 0 σ = 2 * (1 - σ ^ (K + 2)) / ((K + 2) * (1 - σ ^ 2)) := by
  have a : Zz K 0 σ = (1 - σ ^ 2) / 2 := by
    unfold Zz wv; simp only [zero_mul, neg_zero, exp_zero, mul_one]; rw [integral_id]; ring
  have b : ∫ v in σ..1, v ^ K * wv K 0 v = (1 - σ ^ (K + 2)) / (K + 2) := by
    have : ∀ v : ℝ, v ^ K * wv K 0 v = v ^ (K + 1) := fun v => by unfold wv; simp only [zero_mul, neg_zero, exp_zero, mul_one]; ring
    simp only [this]; rw [integral_pow]; push_cast; rw [one_pow]; congr 1; ring
  have p : 0 < 1 - σ ^ 2 := by nlinarith
  unfold meanK; rw [a, b]; field_simp
end

/-- The mean of `z ^ K` rises with `σ`. -/
lemma mean_rises (K : ℕ) (r : ℝ) {σ σ' : ℝ} (h0 : 0 ≤ σ) (h : σ ≤ σ') (h1 : σ' < 1) : meanK K r σ ≤ meanK K r σ' := by
  have cw := wv_cont K r
  have cp : Continuous fun v => v ^ K * wv K r v := (continuous_pow K).mul cw
  have Z := Zz_pos K r h0 (h.trans_lt h1)
  have Z' := Zz_pos K r (h0.trans h) h1
  set X := ∫ v in σ..σ', wv K r v with eX
  set Y := ∫ v in σ..σ', v ^ K * wv K r v with eY
  have e1 : Zz K r σ = X + Zz K r σ' := (intervalIntegral.integral_add_adjacent_intervals (cw.intervalIntegrable _ _) (cw.intervalIntegrable _ _)).symm
  have e2 : ∫ v in σ..1, v ^ K * wv K r v = Y + ∫ v in σ'..1, v ^ K * wv K r v := (intervalIntegral.integral_add_adjacent_intervals (cp.intervalIntegrable _ _) (cp.intervalIntegrable _ _)).symm
  have X0 : 0 ≤ X := intervalIntegral.integral_nonneg h fun v hv => mul_nonneg (h0.trans hv.1) (exp_pos _).le
  have a : Y ≤ σ' ^ K * X := by
    rw [eX, eY, ← intervalIntegral.integral_const_mul]
    exact intervalIntegral.integral_mono_on h (cp.intervalIntegrable _ _) ((continuous_const.mul cw).intervalIntegrable _ _) fun v hv => mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (h0.trans hv.1) hv.2 K) (mul_nonneg (h0.trans hv.1) (exp_pos _).le)
  have b : σ' ^ K * Zz K r σ' ≤ ∫ v in σ'..1, v ^ K * wv K r v := by
    unfold Zz; rw [← intervalIntegral.integral_const_mul]
    exact intervalIntegral.integral_mono_on h1.le ((continuous_const.mul cw).intervalIntegrable _ _) (cp.intervalIntegrable _ _) fun v hv => mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (h0.trans h) hv.1 K) (mul_nonneg ((h0.trans h).trans hv.1) (exp_pos _).le)
  unfold meanK
  rw [div_le_div_iff₀ Z Z', e1, e2]
  have c := mul_le_mul_of_nonneg_right a Z'.le
  have d := mul_le_mul_of_nonneg_left b X0
  nlinarith

/-- The log of what is expected is concave in `σ`. -/
lemma logZ_concave (K : ℕ) {r : ℝ} (hr : 0 ≤ r) : ConcaveOn ℝ (Ico 0 1) fun σ => log (Zz K r σ) := by
  have cw := wv_cont K r
  have dZ : ∀ σ, HasDerivAt (Zz K r) (-wv K r σ) σ := fun σ => intervalIntegral.integral_hasDerivAt_left (cw.intervalIntegrable _ _) (cw.stronglyMeasurableAtFilter _ _) cw.continuousAt
  have dw : ∀ v : ℝ, HasDerivAt (wv K r) (exp (-(r * v ^ K)) * (1 - r * (K * v ^ (K - 1)) * v)) v := fun v => by
    have e : HasDerivAt (fun v : ℝ => exp (-(r * v ^ K))) (exp (-(r * v ^ K)) * -(r * (K * v ^ (K - 1)))) v := by simpa using (((hasDerivAt_pow K v).const_mul r).neg).exp
    refine ((hasDerivAt_id v).mul e).congr_deriv ?_
    simp only [id]; ring
  have Zp : ∀ σ ∈ Ico (0:ℝ) 1, 0 < Zz K r σ := fun σ hσ => Zz_pos K r hσ.1 hσ.2
  have dL : ∀ σ ∈ Ico (0:ℝ) 1, HasDerivAt (fun σ => log (Zz K r σ)) (-wv K r σ / Zz K r σ) σ := fun σ hσ => (dZ σ).log (Zp σ hσ).ne'
  refine AntitoneOn.concaveOn_of_deriv (convex_Ico 0 1) (fun σ hσ => (dL σ hσ).continuousAt.continuousWithinAt) (fun σ hσ => (dL σ (interior_subset hσ)).differentiableAt.differentiableWithinAt) ?_
  rw [interior_Ico]
  have up : MonotoneOn (fun σ => wv K r σ / Zz K r σ) (Ico 0 1) := by
    have d : ∀ σ ∈ Ico (0:ℝ) 1, HasDerivAt (fun σ => wv K r σ / Zz K r σ) ((exp (-(r * σ ^ K)) * (1 - r * (K * σ ^ (K - 1)) * σ) * Zz K r σ - wv K r σ * -wv K r σ) / Zz K r σ ^ 2) σ := fun σ hσ => (dw σ).div (dZ σ) (Zp σ hσ).ne'
    refine monotoneOn_of_deriv_nonneg (convex_Ico 0 1) (fun σ hσ => (d σ hσ).continuousAt.continuousWithinAt) (fun σ hσ => (d σ (interior_subset hσ)).differentiableAt.differentiableWithinAt) fun σ hσ => ?_
    rw [(d σ (interior_subset hσ)).deriv]
    rw [interior_Ico] at hσ
    refine div_nonneg ?_ (sq_nonneg _)
    -- the slope of the log of the rate falls, so what is left of the rate is at most its slope there times the whole
    set H := 1 - r * (K * σ ^ (K - 1)) * σ with eH
    have cd : Continuous fun v : ℝ => exp (-(r * v ^ K)) * (1 - r * (K * v ^ (K - 1)) * v) := by fun_prop
    have i := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := σ) (b := 1) (fun v _ => dw v) (cd.intervalIntegrable _ _)
    have le : ∫ v in σ..1, exp (-(r * v ^ K)) * (1 - r * (K * v ^ (K - 1)) * v) ≤ ∫ v in σ..1, H / σ * wv K r v := by
      refine intervalIntegral.integral_mono_on hσ.2.le (cd.intervalIntegrable _ _) ((continuous_const.mul cw).intervalIntegrable _ _) fun v hv => ?_
      have v0 := hσ.1.trans_le hv.1
      have m : (1 - r * (K * v ^ (K - 1)) * v) ≤ H / σ * v := by
        rw [div_mul_eq_mul_div, le_div_iff₀ hσ.1, eH]
        have p := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hσ.1.le hv.1 (K - 1)) (Nat.cast_nonneg (α := ℝ) K)) hr
        have q := mul_le_mul_of_nonneg_right p (mul_nonneg v0.le hσ.1.le)
        nlinarith [hv.1]
      have := mul_le_mul_of_nonneg_left m (exp_pos (-(r * v ^ K))).le
      unfold wv; linarith
    rw [i, intervalIntegral.integral_const_mul] at le
    have le : wv K r 1 - wv K r σ ≤ H / σ * Zz K r σ := le
    have w1 := (wv_pos K r one_pos).le
    have wσ := wv_pos K r hσ.1
    have e : exp (-(r * σ ^ K)) * H * Zz K r σ = wv K r σ * (H / σ * Zz K r σ) := by have := hσ.1.ne'; unfold wv; field_simp
    rw [e]
    have := mul_le_mul_of_nonneg_left (show -wv K r σ ≤ H / σ * Zz K r σ by linarith) wσ.le
    linarith
  intro a ha b hb hab
  rw [(dL a ⟨ha.1.le, ha.2⟩).deriv, (dL b ⟨hb.1.le, hb.2⟩).deriv, neg_div, neg_div, neg_le_neg_iff]
  exact up ⟨ha.1.le, ha.2⟩ ⟨hb.1.le, hb.2⟩ hab

/-! ## `P` in `r` -/

open Classical in
/-- The sum of the `z ^ K`. -/
noncomputable def powers (K : ℕ) (D : OneSystem ι) (E : Finset ι) (τ p : ℝ) : ℝ := ∑ i ∈ E, D.m i * z1 τ p (D.x i) ^ K + ∑ i ∈ Eᶜ, D.m i * z2 D τ p (D.x i) ^ K

/-- The slope of `P` in `r`. -/
noncomputable def slopeR (K : ℕ) (D : OneSystem ι) (E : Finset ι) (τ r p : ℝ) : ℝ := D.N * meanK K r ((1 - p) * D.s / τ) - powers K D E τ p

open Classical in
/-- The concave part of `P` in `p`. -/
noncomputable def conP (K : ℕ) (D : OneSystem ι) (E : Finset ι) (τ r p : ℝ) : ℝ :=
  2 * D.many E * log (1 - p) + D.many Eᶜ * log p + ∑ i ∈ Eᶜ, D.m i * log (z2 D τ p (D.x i)) - r * powers K D E τ p + (∑ i ∈ E, D.m i * log (D.x i) - 2 * D.many E * log τ - D.many Eᶜ * log (D.T - τ))

/-- The other part. -/
noncomputable def cvxP (K : ℕ) (D : OneSystem ι) (τ r p : ℝ) : ℝ := -(D.N * log (Zz K r ((1 - p) * D.s / τ)))

section
variable {E : Finset ι} {τ : ℝ} (h : D.Legal) (hx : ∀ i, 0 < D.x i) (pl : Place D E τ) {K : ℕ}
include h hx pl

lemma rise_parts (r : ℝ) {p : ℝ} (hp : p ∈ Ioo (0:ℝ) 1) : riseQ K D E τ r p = conP K D E τ r p + cvxP K D τ r p := by
  classical
  rw [rise_page_form h hx pl.after pl.till K E r hp]; unfold conP cvxP powers Zz; ring

lemma sig_in {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) : 0 ≤ (1 - p) * D.s / τ ∧ (1 - p) * D.s / τ < 1 := by
  have t0 := h.s_nonneg.trans_lt pl.after
  refine ⟨div_nonneg (mul_nonneg (by linarith) h.s_nonneg) t0.le, ?_⟩
  rw [div_lt_one t0]; exact (mul_le_of_le_one_left h.s_nonneg (by linarith)).trans_lt pl.after

lemma slopeR_right (r : ℝ) {p : ℝ} (hp : p ∈ Ioo (0:ℝ) 1) : HasDerivAt (fun r => riseQ K D E τ r p) (slopeR K D E τ r p) r := by
  classical
  obtain ⟨s0, s1⟩ := sig_in h hx pl hp.1.le hp.2.le
  have e : (fun r => riseQ K D E τ r p) = fun r => conP K D E τ r p + cvxP K D τ r p := funext fun r => rise_parts h hx pl r hp
  rw [e]
  have d1 : HasDerivAt (fun r => conP K D E τ r p) (-powers K D E τ p) r := by
    unfold conP
    exact ((((hasDerivAt_id r).mul_const (powers K D E τ p)).const_sub _).add_const _).congr_deriv (by ring)
  exact (d1.add (((logZ_slope s0 s1 K r).const_mul D.N).neg)).congr_deriv (by unfold slopeR; ring)

lemma slopeR_falls (hK : 1 ≤ K) {p : ℝ} (hp : p ∈ Ioo (0:ℝ) 1) : StrictAnti fun r => slopeR K D E τ r p := fun a b hab => by
  obtain ⟨s0, s1⟩ := sig_in h hx pl hp.1.le hp.2.le
  have := mul_lt_mul_of_pos_left (mean_falls s0 s1 hK hab) (N_pos h)
  show slopeR K D E τ b p < slopeR K D E τ a p
  unfold slopeR; linarith

/-- **Theorem 15b (1)** of growth.rst: for every `p`, `P` is concave in `r`, and strictly. -/
theorem growth_rising_concave (hK : 1 ≤ K) {p : ℝ} (hp : p ∈ Ioo (0:ℝ) 1) : StrictConcaveOn ℝ univ fun r => riseQ K D E τ r p := by
  refine StrictAntiOn.strictConcaveOn_of_deriv convex_univ (fun r _ => (slopeR_right h hx pl r hp).continuousAt.continuousWithinAt) ?_
  rw [interior_univ]
  intro a _ b _ hab
  rw [(slopeR_right h hx pl a hp).deriv, (slopeR_right h hx pl b hp).deriv]; exact slopeR_falls h hx pl hK hp hab

/-- `P` is below its tangent in `r`. -/
lemma below_r (hK : 1 ≤ K) {p : ℝ} (hp : p ∈ Ioo (0:ℝ) 1) (r r' : ℝ) : riseQ K D E τ r' p ≤ riseQ K D E τ r p + slopeR K D E τ r p * (r' - r) := by
  have c := (growth_rising_concave h hx pl hK hp).concaveOn
  have d := slopeR_right h hx pl r hp (K := K)
  rcases lt_trichotomy r r' with l | l | l
  · have := c.slope_le_of_hasDerivAt (mem_univ r) (mem_univ r') l d
    rw [slope_def_field, div_le_iff₀ (sub_pos.2 l)] at this; linarith
  · subst l; simp
  · have := c.le_slope_of_hasDerivAt (mem_univ r') (mem_univ r) l d
    rw [slope_def_field, le_div_iff₀ (sub_pos.2 l)] at this; linarith

/-! ## `P` in `p` -/

/-- **Theorem 15b (2)** of growth.rst: for every `r ≥ 0`, `P` is a concave function of `p` less a concave one. -/
theorem growth_rising_split {r : ℝ} (hr : 0 ≤ r) : ConcaveOn ℝ (Ioo 0 1) (conP K D E τ r) ∧ ConvexOn ℝ (Icc 0 1) (cvxP K D τ r) ∧ ∀ p ∈ Ioo (0:ℝ) 1, riseQ K D E τ r p = conP K D E τ r p + cvxP K D τ r p := by
  classical
  have t0 := h.s_nonneg.trans_lt pl.after
  have T := sub_pos.2 pl.till
  refine ⟨?_, ?_, fun p hp => rise_parts h hx pl r hp⟩
  · have lin1 : ∀ x, ∀ a b p q : ℝ, p + q = 1 → z1 τ (p * a + q * b) x = p * z1 τ a x + q * z1 τ b x := fun x a b p q e => by
      have : q = 1 - p := by linarith
      subst this; unfold z1; ring
    have lin2 : ∀ x, ∀ a b p q : ℝ, p + q = 1 → z2 D τ (p * a + q * b) x = p * z2 D τ a x + q * z2 D τ b x := fun x a b p q e => by
      have : q = 1 - p := by linarith
      subst this; unfold z2; ring
    have pos1 : ∀ i, ∀ p ∈ Ioo (0:ℝ) 1, 0 ≤ z1 τ p (D.x i) := fun i p hp => div_nonneg (mul_nonneg (sub_pos.2 hp.2).le (hx i).le) t0.le
    have pos2 : ∀ i ∉ E, ∀ p ∈ Ioo (0:ℝ) 1, 0 < z2 D τ p (D.x i) := fun i hi p hp => (sub_pos.2 hp.2).trans_le (by
      unfold z2; have := div_nonneg (mul_nonneg hp.1.le (sub_nonneg.2 (pl.late i hi))) T.le; linarith)
    refine ⟨convex_Ioo 0 1, fun a ha b hb p q hp hq hpq => ?_⟩
    simp only [smul_eq_mul]
    have L := strictConcaveOn_log_Ioi.concaveOn
    have q1 : q = 1 - p := by linarith
    have c1 := L.2 (show 1 - a ∈ Ioi (0:ℝ) from sub_pos.2 ha.2) (show 1 - b ∈ Ioi (0:ℝ) from sub_pos.2 hb.2) hp hq hpq
    have c2 := L.2 (show a ∈ Ioi (0:ℝ) from ha.1) (show b ∈ Ioi (0:ℝ) from hb.1) hp hq hpq
    simp only [smul_eq_mul] at c1 c2
    rw [show p * (1 - a) + q * (1 - b) = 1 - (p * a + q * b) by rw [q1]; ring] at c1
    obtain ⟨n1, n2⟩ := counts_pos h pl
    have n2' : 0 < D.many Eᶜ := by have := many_add (D := D) E; linarith
    have d1 := mul_le_mul_of_nonneg_left c1 (by linarith : 0 ≤ 2 * D.many E)
    have d2 := mul_le_mul_of_nonneg_left c2 n2'.le
    have d3 : p * ∑ i ∈ Eᶜ, D.m i * log (z2 D τ a (D.x i)) + q * ∑ i ∈ Eᶜ, D.m i * log (z2 D τ b (D.x i)) ≤ ∑ i ∈ Eᶜ, D.m i * log (z2 D τ (p * a + q * b) (D.x i)) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun i hi => ?_
      have hi := Finset.mem_compl.1 hi
      have := L.2 (show z2 D τ a (D.x i) ∈ Ioi (0:ℝ) from pos2 i hi a ha) (show z2 D τ b (D.x i) ∈ Ioi (0:ℝ) from pos2 i hi b hb) hp hq hpq
      simp only [smul_eq_mul] at this
      rw [← lin2 _ a b p q hpq] at this
      have := mul_le_mul_of_nonneg_left this (h.m_pos i).le; linarith
    have cp : ∀ u v : ℝ, 0 ≤ u → 0 ≤ v → (p * u + q * v) ^ K ≤ p * u ^ K + q * v ^ K := fun u v hu hv => by
      simpa only [smul_eq_mul] using (convexOn_pow K).2 (show u ∈ Ici (0:ℝ) from hu) (show v ∈ Ici (0:ℝ) from hv) hp hq hpq
    have d4 : powers K D E τ (p * a + q * b) ≤ p * powers K D E τ a + q * powers K D E τ b := by
      unfold powers
      rw [mul_add, mul_add, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, add_add_add_comm, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      refine add_le_add (Finset.sum_le_sum fun i _ => ?_) (Finset.sum_le_sum fun i hi => ?_)
      · rw [lin1 _ a b p q hpq]; have := mul_le_mul_of_nonneg_left (cp _ _ (pos1 i a ha) (pos1 i b hb)) (h.m_pos i).le; linarith
      · have hi := Finset.mem_compl.1 hi
        rw [lin2 _ a b p q hpq]; have := mul_le_mul_of_nonneg_left (cp _ _ (pos2 i hi a ha).le (pos2 i hi b hb).le) (h.m_pos i).le; linarith
    have d5 := mul_le_mul_of_nonneg_left d4 hr
    unfold conP
    set F := ∑ i ∈ E, D.m i * log (D.x i) - 2 * D.many E * log τ - D.many Eᶜ * log (D.T - τ)
    have f : F = p * F + q * F := by rw [← add_mul, hpq, one_mul]
    linarith
  · refine ⟨convex_Icc 0 1, fun a ha b hb p q hp hq hpq => ?_⟩
    have q1 : q = 1 - p := by linarith
    have c := (logZ_concave K hr).2 (show (1 - a) * D.s / τ ∈ Ico (0:ℝ) 1 from sig_in h hx pl ha.1 ha.2) (show (1 - b) * D.s / τ ∈ Ico (0:ℝ) 1 from sig_in h hx pl hb.1 hb.2) hp hq hpq
    simp only [smul_eq_mul] at c ⊢
    rw [show p * ((1 - a) * D.s / τ) + q * ((1 - b) * D.s / τ) = (1 - (p * a + q * b)) * D.s / τ by rw [q1]; ring] at c
    have := mul_le_mul_of_nonneg_left c (N_pos h).le
    unfold cvxP; linarith

/-- **Theorem 15b (3)** of growth.rst: a ceiling for `p` from `a` to `b` and every `r ≥ 0`. `d` is the slope at the middle of the concave part at `rm`; `gl` and `gh` are bounds of the slope in `r` at `rm`. -/
theorem growth_rising_ceiling (hK : 1 ≤ K) {a b rl rm rh gl gh d : ℝ} (ha : 0 ≤ a) (hab : a < b) (hb : b ≤ 1) (hm : 0 ≤ rm) (hh : rm < rh) (hl : rl ≤ rm)
    (hd : HasDerivAt (conP K D E τ rm) d ((a + b) / 2)) (g : ∀ p ∈ Icc a b ∩ Ioo 0 1, gl ≤ slopeR K D E τ rm p ∧ slopeR K D E τ rm p ≤ gh) (high : ∀ p ∈ Icc a b ∩ Ioo 0 1, slopeR K D E τ rh p < 0)
    (low : rl = 0 ∨ ∀ p ∈ Icc a b ∩ Ioo 0 1, 0 < slopeR K D E τ rl p) {r p : ℝ} (hr : 0 ≤ r) (hp : p ∈ Icc a b ∩ Ioo 0 1) :
    riseQ K D E τ r p ≤ max (conP K D E τ rm ((a + b) / 2) + d * (a - (a + b) / 2) + cvxP K D τ rm a) (conP K D E τ rm ((a + b) / 2) + d * (b - (a + b) / 2) + cvxP K D τ rm b) + max 0 (max (gh * (rh - rm)) (-gl * (rm - rl))) := by
  obtain ⟨c1, c2, c3⟩ := growth_rising_split h hx pl (K := K) hm
  have mid : (a + b) / 2 ∈ Ioo (0:ℝ) 1 := ⟨by linarith, by linarith⟩
  -- at `rm`
  have atm : riseQ K D E τ rm p ≤ max (conP K D E τ rm ((a + b) / 2) + d * (a - (a + b) / 2) + cvxP K D τ rm a) (conP K D E τ rm ((a + b) / 2) + d * (b - (a + b) / 2) + cvxP K D τ rm b) := by
    rw [c3 p hp.2]
    have t : conP K D E τ rm p ≤ conP K D E τ rm ((a + b) / 2) + d * (p - (a + b) / 2) := by
      rcases lt_trichotomy p ((a + b) / 2) with l | l | l
      · have := c1.le_slope_of_hasDerivAt hp.2 mid l hd
        rw [slope_def_field, le_div_iff₀ (sub_pos.2 l)] at this; linarith
      · rw [← l]; simp
      · have := c1.slope_le_of_hasDerivAt mid hp.2 l hd
        rw [slope_def_field, div_le_iff₀ (sub_pos.2 l)] at this; linarith
    have cv : ConvexOn ℝ (Icc a b) fun p => conP K D E τ rm ((a + b) / 2) + d * (p - (a + b) / 2) + cvxP K D τ rm p := by
      refine ConvexOn.add ⟨convex_Icc a b, fun x _ y _ u v _ _ huv => le_of_eq ?_⟩ (c2.subset (Icc_subset_Icc ha hb) (convex_Icc a b))
      have : v = 1 - u := by linarith
      subst this; simp only [smul_eq_mul]; ring
    have := cv.le_max_of_mem_Icc (left_mem_Icc.2 hab.le) (right_mem_Icc.2 hab.le) hp.1
    exact (add_le_add_left t _).trans this
  -- what is gained in `r`
  have gain : riseQ K D E τ r p ≤ riseQ K D E τ rm p + max 0 (max (gh * (rh - rm)) (-gl * (rm - rl))) := by
    obtain ⟨g1, g2⟩ := g p hp
    have B := fun r r' => below_r h hx pl hK hp.2 r r'
    have up : ∀ r, rm ≤ r → r ≤ rh → riseQ K D E τ r p ≤ riseQ K D E τ rm p + max 0 (gh * (rh - rm)) := fun r h1 h2 => by
      have := B rm r
      rcases le_total 0 gh with s | s
      · have x := mul_le_mul_of_nonneg_right g2 (sub_nonneg.2 h1)
        have y := mul_le_mul_of_nonneg_left (sub_le_sub_right h2 rm) s
        have := le_max_right 0 (gh * (rh - rm)); linarith
      · have x := mul_nonpos_of_nonpos_of_nonneg (g2.trans s) (sub_nonneg.2 h1)
        have := le_max_left 0 (gh * (rh - rm)); linarith
    have down : ∀ r, r ≤ rm → rl ≤ r → riseQ K D E τ r p ≤ riseQ K D E τ rm p + max 0 (-gl * (rm - rl)) := fun r h1 h2 => by
      have := B rm r
      rcases le_total gl 0 with s | s
      · have x := mul_le_mul_of_nonneg_right g1 (sub_nonneg.2 h1)
        have y := mul_le_mul_of_nonneg_left (sub_le_sub_left h2 rm) (neg_nonneg.2 s)
        have := le_max_right 0 (-gl * (rm - rl)); linarith
      · have x := mul_nonneg (s.trans g1) (sub_nonneg.2 h1)
        have := le_max_left 0 (-gl * (rm - rl)); linarith
    have m1 : max 0 (gh * (rh - rm)) ≤ max 0 (max (gh * (rh - rm)) (-gl * (rm - rl))) := max_le_max le_rfl (le_max_left _ _)
    have m2 : max 0 (-gl * (rm - rl)) ≤ max 0 (max (gh * (rh - rm)) (-gl * (rm - rl))) := max_le_max le_rfl (le_max_right _ _)
    rcases le_total rm r with l | l
    · rcases le_total r rh with k | k
      · linarith [up r l k]
      · have := B rh r
        have x := mul_nonpos_of_nonpos_of_nonneg (high p hp).le (sub_nonneg.2 k)
        linarith [up rh hh.le le_rfl]
    · rcases le_total rl r with k | k
      · linarith [down r l k]
      · rcases low with z | z
        · have : r = rl := le_antisymm k (by rw [z]; exact hr)
          rw [this]; linarith [down rl hl le_rfl]
        · have := B rl r
          have x := mul_nonneg (z p hp).le (sub_nonneg.2 k)
          linarith [down rl hl le_rfl]
  linarith

/-- After Theorem 15b of growth.rst: for `p` from `a` to `b` the slope of `P` in `r` is bounded by the means at the ends of `σ` and by the least and the greatest of the sum of the `z ^ K`. -/
theorem growth_rising_slope_between (r : ℝ) {a b ql qh p : ℝ} (ha : 0 ≤ a) (hb : b ≤ 1) (hp : p ∈ Icc a b) (hq : ql ≤ powers K D E τ p ∧ powers K D E τ p ≤ qh) :
    D.N * meanK K r ((1 - b) * D.s / τ) - qh ≤ slopeR K D E τ r p ∧ slopeR K D E τ r p ≤ D.N * meanK K r ((1 - a) * D.s / τ) - ql := by
  have t0 := h.s_nonneg.trans_lt pl.after
  have mono : ∀ u v : ℝ, u ≤ v → (1 - v) * D.s / τ ≤ (1 - u) * D.s / τ := fun u v huv => div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right (by linarith) h.s_nonneg) t0.le
  have a1 := mean_rises K r (sig_in h hx pl (ha.trans (hp.1.trans hp.2)) hb).1 (mono p b hp.2) (sig_in h hx pl (ha.trans hp.1) (hp.2.trans hb)).2
  have a2 := mean_rises K r (sig_in h hx pl (ha.trans hp.1) (hp.2.trans hb)).1 (mono a p hp.1) (sig_in h hx pl ha (hp.1.trans (hp.2.trans hb))).2
  have b1 := mul_le_mul_of_nonneg_left a1 (N_pos h).le
  have b2 := mul_le_mul_of_nonneg_left a2 (N_pos h).le
  unfold slopeR; constructor <;> linarith [hq.1, hq.2]
end

end Surpyval.GrowthChangeRisingCeiling

#print axioms Surpyval.GrowthChangeRisingCeiling.growth_rising_concave
#print axioms Surpyval.GrowthChangeRisingCeiling.growth_rising_split
#print axioms Surpyval.GrowthChangeRisingCeiling.growth_rising_ceiling
#print axioms Surpyval.GrowthChangeRisingCeiling.growth_rising_slope_between
