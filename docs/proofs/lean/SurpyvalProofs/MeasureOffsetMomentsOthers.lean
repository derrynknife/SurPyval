import SurpyvalProofs.MeasureOffsetMomentsDensity

/-!
# The laws that an offset Weibull in a window with an end is compared with

From the section "One window with an end" of `docs/proofs/moments_offset_windows.rst`. Each is given by its density on the window, and its moments are integrals (`lawBy`, `momentBy`).

* `tiltLaw c a b`: the density goes as `e ^ (c x)` on `(a, b]`. `one_tilt`: one `c` gives each mean inside the window; without a start it is `1 / (b - m)`, and the variance `(b - m) ^ 2`
  (`tilt_from_bot`). That law is the page's `T`.
* `distancePower h e a b`: the density goes as `(x - h) ^ e` on `(a, b]`, with `h ≤ a`. The page's `P_h` is `risingTo h b m`, with the exponent `(m - h) / (b - m) - 1`; `rising_numbers` has its
  mean `m`, its variance `V_h` and its skewness in closed form, and `widest_falls` that `V_h` falls in `h`.
* `gumbelLaw κ μ a b`: the density goes as `e ^ (κ x - μ e ^ (κ x))`.
* `weibull_begins`, `tilt_begins`, `power_begins`, `gumbel_begins`: what `next_order` needs of them.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.MeasureOffsetMomentsOthers

open MeasureOffsetMomentsTurns MeasureOffsetMomentsSlopes MeasureOffsetMomentsLaw MeasureOffsetMomentsPlace MeasureOffsetMomentsSkew MeasureOffsetMomentsWindow MeasureOffsetMomentsDensity
open MeasureWindowMoments MeasureWindowWeibull

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## Means of a function -/

/-- The mean of `f` under a law by its density. -/
lemma mean_of {w r : ℝ → ℝ} {u a : WithBot ℝ} {b : WithTop ℝ} (F : Begins w r u a b) (f : ℝ → ℝ) : ∫ x, f x ∂lawBy w a b = (∫ x in span a b, f x * w x) / ∫ x in span a b, w x := by
  have m : Measurable fun x => ENNReal.ofReal (w x) := F.meas.ennreal_ofReal
  have e : ∫ x in span a b, f x ∂(volume.withDensity fun x => ENNReal.ofReal (w x)) = ∫ x in span a b, f x * w x := by
    rw [restrict_withDensity (span_meas a b), integral_withDensity_eq_integral_toReal_smul m (Eventually.of_forall fun x => ENNReal.ofReal_lt_top)]
    refine setIntegral_congr_fun (span_meas a b) fun x hx => ?_
    simp only [smul_eq_mul]
    rw [ENNReal.toReal_ofReal (F.nonneg x hx), mul_comm]
  rw [lawBy, ProbabilityTheory.cond, integral_smul_measure, e, F.measure (span_meas a b) subset_rfl, ENNReal.toReal_inv, ENNReal.toReal_ofReal F.mass.le, smul_eq_mul]
  ring

lemma span_real (a b : ℝ) : span (a : WithBot ℝ) (b : WithTop ℝ) = Ioc a b := by
  ext x; simp [span]

lemma span_bot (b : ℝ) : span ⊥ (b : WithTop ℝ) = Iic b := by
  ext x; simp [span, WithBot.bot_lt_coe]

lemma after_real (a b : ℝ) : openWindow (a : WithBot ℝ) (b : WithTop ℝ) = Ioo a b := by
  ext x; simp [openWindow]

/-! ## The Weibull -/

lemma weibull_begins {γ α β : ℝ} {a : WithBot ℝ} {b : WithTop ℝ} (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) :
    Begins (offsetDens γ α β) (logSlope γ (α ^ (-β)) β) (max a γ) a b := by
  have c := rpow_pos_of_pos hα (-β)
  have e : ∀ x, γ < x → offsetDens γ α β x = rateAt γ (α ^ (-β)) β x := fun x hx => by
    rw [offsetDens, ite_eq_right (not_le.mpr hx), dens_rate hα (sub_pos.mpr hx)]; rfl
  refine ⟨dens_meas γ α β, le_max_left _ _, ?_, fun x hx hu => ?_, fun x hx => ?_, fun x hx => ?_, fun k _ => ?_⟩
  · obtain ⟨y, hy⟩ := h.2
    have m : max a (γ : WithBot ℝ) < (max y (γ + 1) : ℝ) := max_lt (hy.1.trans_le (WithBot.coe_le_coe.mpr (le_max_left _ _)))
      (WithBot.coe_lt_coe.mpr ((lt_add_one γ).trans_le (le_max_right _ _)))
    induction b using WithTop.recTopCoe with
    | top => exact ⟨_, m, WithTop.coe_lt_top _⟩
    | coe b =>
      have hb : max a (γ : WithBot ℝ) < (b : WithBot ℝ) := max_lt (hy.1.trans_le (WithBot.coe_le_coe.mpr (WithTop.coe_le_coe.mp hy.2))) (WithBot.coe_lt_coe.mpr (WithTop.coe_lt_coe.mp h.1))
      obtain ⟨d, d1, d2⟩ := exists_between hb
      lift d to ℝ using (bot_le.trans_lt d1).ne'
      exact ⟨d, d1, WithTop.coe_lt_coe.mpr (WithBot.coe_lt_coe.mp d2)⟩
  · rcases le_max_iff.mp hu with q | q
    · exact absurd hx.1 (not_lt.mpr q)
    · exact ite_eq_left (WithBot.coe_le_coe.mp q)
  · have := WithBot.coe_lt_coe.mp ((le_max_right _ _).trans_lt hx.1)
    rw [e x this]; exact rateAt_above c hβ this
  · have hx := WithBot.coe_lt_coe.mp ((le_max_right _ _).trans_lt hx.1)
    have p := rateAt_above c hβ hx
    have d := (logSlope_is_slope c hβ hx).exp
    rw [exp_log p] at d
    rw [e x hx, mul_comm]
    refine d.congr_of_eventuallyEq ?_
    filter_upwards [lt_mem_nhds hx] with y hy
    rw [e y hy, exp_log (rateAt_above c hβ hy)]
  · have i := MeasureOffsetMomentsPlace.moment_finite hα hβ h k
    have p := window_mass hα hβ h
    rw [lawGiven, ProbabilityTheory.cond, integrable_smul_measure (ENNReal.inv_ne_zero.mpr (by rw [law_of_set hα hβ (span_meas a b) (dens_integrable hα hβ h)]; exact ENNReal.ofReal_ne_top))
      (ENNReal.inv_ne_top.mpr (by rw [law_of_set hα hβ (span_meas a b) (dens_integrable hα hβ h)]; exact (ENNReal.ofReal_pos.mpr p).ne')), offsetLaw, restrict_withDensity (span_meas a b),
      integrable_withDensity_iff_integrable_smul' (dens_meas γ α β).ennreal_ofReal (Eventually.of_forall fun x => ENNReal.ofReal_lt_top)] at i
    refine i.congr (Eventually.of_forall fun x => ?_)
    simp only [smul_eq_mul]
    rw [ENNReal.toReal_ofReal (dens_nonneg hα hβ x), mul_comm]

/-! ## Densities that fall off at both ends -/

lemma abs_exp_integrable {c : ℝ} (hc : 0 < c) (k : ℕ) : Integrable fun x : ℝ => |x| ^ k * exp (-(c * |x|)) := by
  by_contra h
  have e := integral_comp_abs (f := fun x => x ^ k * exp (-(c * x)))
  rw [integral_undef h] at e
  have g := integral_rpow_mul_exp_neg_mul_Ioi (a := k + 1) (r := c) (by positivity) hc
  simp only [add_sub_cancel_right, rpow_natCast] at g
  rw [g] at e
  have : 0 < (1 / c) ^ ((k : ℝ) + 1) * Real.Gamma ((k : ℝ) + 1) := mul_pos (by positivity) (Real.Gamma_pos_of_pos (by positivity))
  linarith

lemma bounded_by_exp {w : ℝ → ℝ} (hw : Measurable w) {c C : ℝ} (hc : 0 < c) {S : Set ℝ} (hS : MeasurableSet S) (h : ∀ x ∈ S, |w x| ≤ C * exp (-(c * |x|))) (k : ℕ) :
    IntegrableOn (fun x => x ^ k * w x) S := by
  refine ((abs_exp_integrable hc k).const_mul C).integrableOn.mono' ((measurable_id.pow_const k).mul hw).aestronglyMeasurable ((ae_restrict_iff' hS).mpr (Eventually.of_forall fun x hx => ?_))
  rw [norm_mul, norm_pow, Real.norm_eq_abs, Real.norm_eq_abs]
  calc |x| ^ k * |w x| ≤ |x| ^ k * (C * exp (-(c * |x|))) := mul_le_mul_of_nonneg_left (h x hx) (by positivity)
    _ = _ := by ring

/-! ## `T` -/

/-- The law on `(a, b]` whose density goes as `e ^ (c x)`: the page's `T` for the `c` that gives the mean. -/
noncomputable def tiltLaw (c : ℝ) (a : WithBot ℝ) (b : ℝ) : Measure ℝ := lawBy (fun x => exp (c * x)) a b

lemma tilt_begins {c : ℝ} {a : WithBot ℝ} {b : ℝ} (hab : a < (b : WithBot ℝ)) (hc : a = ⊥ → 0 < c) : Begins (fun x => exp (c * x)) (fun _ => c) a a b := by
  refine ⟨by fun_prop, le_rfl, ?_, fun x hx h => absurd hx.1 (not_lt.mpr h), fun x _ => exp_pos _, fun x _ => ?_, fun k _ => ?_⟩
  · obtain ⟨d, d1, d2⟩ := exists_between hab
    lift d to ℝ using (bot_le.trans_lt d1).ne'
    exact ⟨d, d1, WithTop.coe_lt_coe.mpr (WithBot.coe_lt_coe.mp d2)⟩
  · have := ((hasDerivAt_id x).const_mul c).exp
    simpa [mul_comm] using this
  · induction a using WithBot.recBotCoe with
    | bot =>
      have hc := hc rfl
      refine bounded_by_exp (C := exp (2 * c * |b|)) (by fun_prop) hc (span_meas _ _) (fun x hx => ?_) k
      have hx := WithTop.coe_le_coe.mp hx.2
      rw [abs_of_pos (exp_pos _), ← exp_add, exp_le_exp]
      rcases le_total 0 x with q | q
      · rw [abs_of_nonneg q, abs_of_nonneg (q.trans hx)]; nlinarith
      · rw [abs_of_nonpos q]; have := abs_nonneg b; nlinarith [mul_nonneg hc.le this]
    | coe a =>
      rw [span_real]
      exact ((by fun_prop : Continuous fun x : ℝ => x ^ k * exp (c * x)).integrableOn_Icc).mono_set Ioc_subset_Icc_self

/-- **The mean strictly rises with `c`.** -/
theorem tilt_mean_rises {c c' a b : ℝ} (hab : a < b) (hcc : c < c') : meanOf (tiltLaw c a b) < meanOf (tiltLaw c' a b) := by
  have F := tilt_begins (c := c) (WithBot.coe_lt_coe.mpr hab) fun h => absurd h (WithBot.coe_ne_bot)
  have G := tilt_begins (c := c') (WithBot.coe_lt_coe.mpr hab) fun h => absurd h (WithBot.coe_ne_bot)
  exact mean_order F G le_rfl (not_same F G le_rfl (by obtain ⟨x, hx⟩ := F.some; exact ⟨x, hx, hcc.ne⟩)) fun _ _ => hcc.le

/-- The three numbers by the powers of the distance to any point. -/
lemma numbers_about {μ : Measure ℝ} [IsProbabilityMeasure μ] (i3 : Integrable (fun x : ℝ => x ^ 3) μ) (h : ℝ) :
    meanOf μ = h + ∫ x, (x - h) ^ 1 ∂μ ∧ varOf μ = ∫ x, (x - h) ^ 2 ∂μ - (∫ x, (x - h) ^ 1 ∂μ) ^ 2 ∧
      skewOf μ = skewBy (∫ x, (x - h) ^ 1 ∂μ) (∫ x, (x - h) ^ 2 ∂μ) (∫ x, (x - h) ^ 3 ∂μ) := by
  have i1 : Integrable (fun x : ℝ => x) μ := by simpa using lower_moment (show 1 ≤ 3 by norm_num) i3
  have i2 := lower_moment (show 2 ≤ 3 by norm_num) i3
  have e1 : ∫ x, (x - h) ^ 1 ∂μ = meanOf μ - h := by
    rw [integral_congr_ae (Eventually.of_forall fun x => (by ring : (x - h) ^ 1 = -h + 1 * x + 0 * x ^ 2 + 0 * x ^ 3)), four_terms i1 i2 i3, show ∫ x, x ∂μ = meanOf μ from rfl]; ring
  have e2 : ∫ x, (x - h) ^ 2 ∂μ = ∫ x, x ^ 2 ∂μ - 2 * h * meanOf μ + h ^ 2 := by
    rw [integral_congr_ae (Eventually.of_forall fun x => (by ring : (x - h) ^ 2 = h ^ 2 + -(2 * h) * x + 1 * x ^ 2 + 0 * x ^ 3)), four_terms i1 i2 i3,
      show ∫ x, x ∂μ = meanOf μ from rfl]; ring
  have e3 : ∫ x, (x - h) ^ 3 ∂μ = ∫ x, x ^ 3 ∂μ - 3 * h * ∫ x, x ^ 2 ∂μ + 3 * h ^ 2 * meanOf μ - h ^ 3 := by
    rw [integral_congr_ae (Eventually.of_forall fun x => (by ring : (x - h) ^ 3 = -h ^ 3 + 3 * h ^ 2 * x + -(3 * h) * x ^ 2 + 1 * x ^ 3)), four_terms i1 i2 i3,
      show ∫ x, x ∂μ = meanOf μ from rfl]; ring
  have v := var_by_moments i2
  have v' : varOf μ = ∫ x, (x - h) ^ 2 ∂μ - (∫ x, (x - h) ^ 1 ∂μ) ^ 2 := by rw [v, e1, e2]; ring
  refine ⟨by rw [e1]; ring, v', ?_⟩
  rw [skewOf, third_by_moments i3, skewBy, ← v']
  congr 1
  rw [e1, e2, e3]; ring

/-- **`T` without a start of the window**: the mean is `b - 1 / c` and the variance `1 / c ^ 2`. So for the mean `m` the page's `c` is `1 / (b - m)` and `V_T` is `(b - m) ^ 2`. -/
theorem tilt_from_bot {c : ℝ} (hc : 0 < c) (b : ℝ) : meanOf (tiltLaw c ⊥ b) = b - 1 / c ∧ varOf (tiltLaw c ⊥ b) = (1 / c) ^ 2 := by
  have F := tilt_begins (c := c) (WithBot.bot_lt_coe b) fun _ => hc
  have p := F.probability
  have J : ∀ j : ℕ, ∫ x in Iic b, (x - b) ^ j * exp (c * x) = exp (c * b) * ((-1) ^ j * ((1 / c) ^ ((j : ℝ) + 1) * Real.Gamma ((j : ℝ) + 1))) := fun j => by
    have g := integral_rpow_mul_exp_neg_mul_Ioi (a := j + 1) (r := c) (by positivity) hc
    simp only [add_sub_cancel_right, rpow_natCast] at g
    rw [← g, ← integral_Ici_eq_integral_Ioi, ← integral_indicator measurableSet_Iic, ← integral_indicator measurableSet_Ici, ← integral_const_mul, ← integral_const_mul,
      ← integral_sub_left_eq_self (fun y => exp (c * b) * ((-1) ^ j * (Ici (0 : ℝ)).indicator (fun y => y ^ j * exp (-(c * y))) y)) volume b]
    refine integral_congr_ae (Eventually.of_forall fun x => ?_)
    by_cases h : x ≤ b
    · have h' : b - x ∈ Ici (0 : ℝ) := by simpa using h
      simp only [indicator_of_mem (show x ∈ Iic b from h), indicator_of_mem h']
      rw [show (x - b) ^ j = (-1) ^ j * (b - x) ^ j by rw [← mul_pow]; ring, show exp (c * x) = exp (c * b) * exp (-(c * (b - x))) by rw [← exp_add]; congr 1; ring]; ring
    · have h' : b - x ∉ Ici (0 : ℝ) := by simpa using h
      simp only [indicator_of_notMem (show x ∉ Iic b from h), indicator_of_notMem h', mul_zero]
  have m0 : ∫ x in Iic b, exp (c * x) = exp (c * b) * (1 / c) := by have := J 0; simpa using this
  have e : ∀ j : ℕ, ∫ x, (x - b) ^ j ∂tiltLaw c ⊥ b = (-1) ^ j * ((1 / c) ^ j * Real.Gamma ((j : ℝ) + 1)) := fun j => by
    rw [tiltLaw, mean_of F, span_bot, J, m0, rpow_add (by positivity), rpow_natCast, rpow_one]
    have := exp_pos (c * b)
    field_simp
  obtain ⟨n1, n2, -⟩ := numbers_about (F.moment_finite le_rfl) b
  have n1 : meanOf (tiltLaw c ⊥ b) = b + ∫ x, (x - b) ^ 1 ∂tiltLaw c ⊥ b := n1
  have n2 : varOf (tiltLaw c ⊥ b) = ∫ x, (x - b) ^ 2 ∂tiltLaw c ⊥ b - (∫ x, (x - b) ^ 1 ∂tiltLaw c ⊥ b) ^ 2 := n2
  rw [e] at n1
  rw [e, e] at n2
  have g1 : Real.Gamma (((1 : ℕ) : ℝ) + 1) = 1 := by rw [Real.Gamma_nat_eq_factorial]; norm_num
  have g2 : Real.Gamma (((2 : ℕ) : ℝ) + 1) = 2 := by rw [Real.Gamma_nat_eq_factorial]; norm_num [Nat.factorial]
  rw [g1] at n1
  rw [g1, g2] at n2
  exact ⟨by rw [n1]; ring, by rw [n2]; ring⟩

/-- The mean of `T` is near the end for a high `c`, and near the start for a low one. -/
lemma tilt_near_ends {a b c : ℝ} (hab : a < b) : (0 < c → b - 1 / c < meanOf (tiltLaw c a b)) ∧ (c < 0 → meanOf (tiltLaw c a b) < a - 1 / c) := by
  have F := tilt_begins (c := c) (WithBot.coe_lt_coe.mpr hab) fun h => absurd h (WithBot.coe_ne_bot)
  have p := F.probability
  have M := F.mass
  rw [span_real] at M
  have n := fun h => (numbers_about (F.moment_finite le_rfl) h).1
  have n : ∀ h : ℝ, meanOf (tiltLaw c a b) = h + (∫ x in Ioc a b, (x - h) * exp (c * x)) / ∫ x in Ioc a b, exp (c * x) := fun h => by
    have := n h
    simp only [pow_one] at this
    rw [mean_of F, span_real] at this
    exact this
  have parts : ∀ h : ℝ, c * ∫ x in Ioc a b, (x - h) * exp (c * x) = (b - h) * exp (c * b) - (a - h) * exp (c * a) - ∫ x in Ioc a b, exp (c * x) := fun h => by
    have d : ∀ x ∈ uIcc a b, HasDerivAt (fun x => (x - h) * exp (c * x)) (exp (c * x) + c * ((x - h) * exp (c * x))) x := fun x _ => by
      have := ((hasDerivAt_id x).sub_const h).mul ((hasDerivAt_id x).const_mul c).exp
      exact this.congr_deriv (by simp only [id, mul_one, one_mul]; ring)
    have i1 : IntervalIntegrable (fun x => exp (c * x)) volume a b := (by fun_prop : Continuous fun x => exp (c * x)).intervalIntegrable _ _
    have i2 : IntervalIntegrable (fun x => c * ((x - h) * exp (c * x))) volume a b := (by fun_prop : Continuous fun x => c * ((x - h) * exp (c * x))).intervalIntegrable _ _
    have := intervalIntegral.integral_eq_sub_of_hasDerivAt d (i1.add i2)
    rw [intervalIntegral.integral_add i1 i2, intervalIntegral.integral_const_mul, intervalIntegral.integral_of_le hab.le, intervalIntegral.integral_of_le hab.le] at this
    linarith
  constructor
  · intro hc
    have k := parts b
    rw [n b]
    have : -(1 / c) < (∫ x in Ioc a b, (x - b) * exp (c * x)) / ∫ x in Ioc a b, exp (c * x) := by
      rw [lt_div_iff₀ M, ← mul_lt_mul_iff_right₀ hc, k]
      have : c * (-(1 / c) * ∫ x in Ioc a b, exp (c * x)) = -∫ x in Ioc a b, exp (c * x) := by field_simp
      rw [this]
      have := mul_pos (sub_pos.mpr hab) (exp_pos (c * a)); linarith
    linarith
  · intro hc
    have c0 := hc.ne
    have k := parts a
    rw [n a]
    have : (∫ x in Ioc a b, (x - a) * exp (c * x)) / ∫ x in Ioc a b, exp (c * x) < -(1 / c) := by
      rw [div_lt_iff₀ M, ← mul_lt_mul_left_of_neg hc, k]
      have : c * (-(1 / c) * ∫ x in Ioc a b, exp (c * x)) = -∫ x in Ioc a b, exp (c * x) := by field_simp
      rw [this]
      have := mul_pos (sub_pos.mpr hab) (exp_pos (c * b)); linarith
    linarith

lemma tilt_mean_continuous {a b : ℝ} (hab : a < b) : Continuous fun c => meanOf (tiltLaw c a b) := by
  have F := fun c => tilt_begins (c := c) (WithBot.coe_lt_coe.mpr hab) fun h => absurd h (WithBot.coe_ne_bot)
  have e : (fun c => meanOf (tiltLaw c a b)) = fun c => (∫ x in a..b, x * exp (c * x)) / ∫ x in a..b, exp (c * x) := funext fun c => by
    rw [intervalIntegral.integral_of_le hab.le, intervalIntegral.integral_of_le hab.le, ← span_real]
    exact mean_of (F c) fun x => x
  rw [e]
  refine (intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' (by fun_prop) a b).div
    (intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' (by fun_prop) a b) fun c => ?_
  have := (F c).mass
  rw [span_real, ← intervalIntegral.integral_of_le hab.le] at this
  exact this.ne'

/-- **For each mean inside the window there is one `T`.** -/
theorem one_tilt {a : WithBot ℝ} {b m : ℝ} (ha : a < (m : WithBot ℝ)) (hb : m < b) : ∃! c, (a = ⊥ → 0 < c) ∧ meanOf (tiltLaw c a b) = m := by
  have d : 0 < b - m := by linarith
  induction a using WithBot.recBotCoe with
  | bot =>
    refine ⟨1 / (b - m), ⟨fun _ => by positivity, ?_⟩, fun c ⟨h1, h2⟩ => ?_⟩
    · rw [(tilt_from_bot (by positivity) b).1]; field_simp; ring
    · have h1 := h1 rfl
      rw [(tilt_from_bot h1 b).1] at h2
      rw [← h2]; field_simp; ring
  | coe a =>
    have ha := WithBot.coe_lt_coe.mp ha
    have hab := ha.trans hb
    have mono : StrictMono fun c => meanOf (tiltLaw c a b) := fun c c' h => tilt_mean_rises hab h
    obtain ⟨c, hc⟩ : m ∈ range fun c => meanOf (tiltLaw c a b) := by
      have lo := (tilt_near_ends (c := -(1 / (m - a))) hab).2 (by rw [neg_lt_zero]; exact one_div_pos.mpr (by linarith))
      have hi := (tilt_near_ends (c := 1 / (b - m)) hab).1 (by positivity)
      rw [one_div_neg_eq_neg_one_div, one_div_one_div] at lo
      rw [one_div_one_div] at hi
      exact mem_range_of_exists_le_of_exists_ge (tilt_mean_continuous hab) ⟨-(1 / (m - a)), by linarith⟩ ⟨1 / (b - m), by linarith⟩
    exact ⟨c, ⟨fun h => absurd h (WithBot.coe_ne_bot), hc⟩, fun c' ⟨_, h⟩ => mono.injective (h.trans hc.symm)⟩

/-! ## Powers of the distance to a point -/

/-- The law on `(a, b]` whose density goes as `(x - h) ^ e`. -/
noncomputable def distancePower (h e : ℝ) (a : WithBot ℝ) (b : ℝ) : Measure ℝ := lawBy (fun x => (x - h) ^ e) a b

lemma power_begins {h e a b : ℝ} (hab : a < b) (ha : h < a ∨ h = a ∧ -1 < e) : Begins (fun x => (x - h) ^ e) (fun x => e / (x - h)) a a b := by
  have hle : h ≤ a := ha.elim le_of_lt fun q => q.1.le
  refine ⟨by fun_prop, le_rfl, ?_, fun x hx h => absurd hx.1 (not_lt.mpr h), fun x hx => ?_, fun x hx => ?_, fun k _ => ?_⟩
  · rw [after_real]; exact nonempty_Ioo.mpr hab
  · rw [span_real] at hx; exact rpow_pos_of_pos (by linarith [hx.1]) _
  · rw [after_real] at hx
    have x0 : 0 < x - h := by linarith [hx.1]
    refine (((hasDerivAt_id x).sub_const h).rpow_const (p := e) (Or.inl x0.ne')).congr_deriv ?_
    simp only [id]; rw [rpow_sub_one x0.ne']; ring
  · rw [span_real, ← integrableOn_Icc_iff_integrableOn_Ioc]
    have i : IntegrableOn (fun x => (x - h) ^ e) (Icc a b) := by
      rcases ha with q | ⟨rfl, q⟩
      · exact ContinuousOn.integrableOn_Icc fun x hx => ((by fun_prop : Continuous fun x : ℝ => x - h).continuousAt.rpow_const
          (Or.inl (by linarith [hx.1] : 0 < x - h).ne')).continuousWithinAt
      · rw [integrableOn_Icc_iff_integrableOn_Ioc, ← intervalIntegrable_iff_integrableOn_Ioc_of_le hab.le]
        have := (intervalIntegral.intervalIntegrable_rpow' (a := 0) (b := b - h) q).comp_sub_right h
        simpa using this
    have := i.mul_continuousOn (g' := fun x : ℝ => x ^ k) (by fun_prop) isCompact_Icc
    exact this.congr (Eventually.of_forall fun x => mul_comm _ _)

/-- The page's `P_h` for the mean `m`: on `(h, b]`, with the density `(x - h) ^ (k - 1)` and `k = (m - h) / (b - m)`. -/
noncomputable def risingTo (h b m : ℝ) : Measure ℝ := distancePower h ((m - h) / (b - m) - 1) h b

/-- The page's `V_h`, for the mean `m`, and `(b - m) ^ 2` for `-∞`. -/
noncomputable def widest (b m : ℝ) : WithBot ℝ → ℝ
  | ⊥ => (b - m) ^ 2
  | (h : ℝ) => (b - m) ^ 2 * ((m - h) / (m - h + 2 * (b - m)))

lemma rising_exponent {h b m : ℝ} (h1 : h < m) (h2 : m < b) : -1 < (m - h) / (b - m) - 1 := by
  have := div_pos (sub_pos.mpr h1) (sub_pos.mpr h2); linarith

/-- **The mean, the variance and the skewness of `P_h`.** With `k = (m - h) / (b - m)`: the mean is `m`, the variance `(b - m) ^ 2 k / (k + 2)`, which is `V_h`, and the skewness
`2 (1 - k) / (k + 3) √((k + 2) / k)`. -/
theorem rising_numbers {h b m : ℝ} (h1 : h < m) (h2 : m < b) : meanOf (risingTo h b m) = m ∧
    (varOf (risingTo h b m) = (b - m) ^ 2 * (((m - h) / (b - m)) / ((m - h) / (b - m) + 2)) ∧ varOf (risingTo h b m) = widest b m h) ∧
      skewOf (risingTo h b m) = 2 * (1 - (m - h) / (b - m)) / ((m - h) / (b - m) + 3) * √(((m - h) / (b - m) + 2) / ((m - h) / (b - m))) := by
  have d : 0 < b - m := by linarith
  have k0 := div_pos (sub_pos.mpr h1) d
  have F := power_begins (h1.trans h2) (Or.inr ⟨rfl, rising_exponent h1 h2⟩)
  have p := F.probability
  obtain ⟨k, hk⟩ : ∃ k, k = (m - h) / (b - m) := ⟨_, rfl⟩
  have B : b - h = (k + 1) * (b - m) := by rw [hk]; field_simp; ring
  have mh : m - h = k * (b - m) := by rw [hk]; field_simp
  rw [← hk] at k0
  have J : ∀ j : ℕ, ∫ x in Ioc h b, (x - h) ^ j * (x - h) ^ (k - 1) = (b - h) ^ j * (b - h) ^ k / (k + j) := fun j => by
    have j0 := Nat.cast_nonneg (α := ℝ) j
    have B0 : 0 < b - h := by linarith
    rw [setIntegral_congr_fun measurableSet_Ioc (g := fun x => (x - h) ^ ((j : ℝ) + (k - 1))) fun x hx => by
      simp only; rw [rpow_add (sub_pos.mpr hx.1), rpow_natCast], ← intervalIntegral.integral_of_le (by linarith), intervalIntegral.integral_comp_sub_right (fun x => x ^ ((j : ℝ) + (k - 1))),
      integral_rpow (Or.inl (by linarith)), sub_self, zero_rpow (by linarith), sub_zero, show (j : ℝ) + (k - 1) + 1 = j + k by ring, rpow_add B0, rpow_natCast, add_comm (j : ℝ) k]
  have e : ∀ j : ℕ, ∫ x, (x - h) ^ j ∂risingTo h b m = (b - h) ^ j * (k / (k + j)) := fun j => by
    have j0 := Nat.cast_nonneg (α := ℝ) j
    have B1 := rpow_pos_of_pos (show 0 < b - h by linarith) k
    have J0 := J 0
    simp only [pow_zero, one_mul, Nat.cast_zero, add_zero] at J0
    rw [risingTo, distancePower, mean_of F, span_real, ← hk, J, J0]
    have : k + j ≠ 0 := by positivity
    field_simp
  obtain ⟨n1, n2, n3⟩ := numbers_about (F.moment_finite le_rfl) h
  change meanOf (risingTo h b m) = h + ∫ x, (x - h) ^ 1 ∂risingTo h b m at n1
  change varOf (risingTo h b m) = ∫ x, (x - h) ^ 2 ∂risingTo h b m - (∫ x, (x - h) ^ 1 ∂risingTo h b m) ^ 2 at n2
  change skewOf (risingTo h b m) = skewBy (∫ x, (x - h) ^ 1 ∂risingTo h b m) (∫ x, (x - h) ^ 2 ∂risingTo h b m) (∫ x, (x - h) ^ 3 ∂risingTo h b m) at n3
  rw [e, B] at n1
  rw [e, e, B] at n2
  rw [e, e, e, B] at n3
  push_cast at n1 n2 n3
  have v : ((k + 1) * (b - m)) ^ 2 * (k / (k + 2)) - (((k + 1) * (b - m)) ^ 1 * (k / (k + 1))) ^ 2 = (b - m) ^ 2 * (k / (k + 2)) := by field_simp; ring
  rw [← hk]
  refine ⟨?_, ⟨n2.trans v, n2.trans (v.trans ?_)⟩, ?_⟩
  · rw [n1]; field_simp; linarith
  · change _ = (b - m) ^ 2 * ((m - h) / (m - h + 2 * (b - m))); rw [mh]; field_simp
  · have q : 0 < k / (k + 2) := by positivity
    have s0 := sqrt_pos.mpr q
    have s1 : √(k / (k + 2)) ^ 2 = k / (k + 2) := sq_sqrt q.le
    rw [n3, skewBy, v, sqrt_mul (sq_nonneg _), sqrt_sq d.le, show (k + 2) / k = (k / (k + 2))⁻¹ by rw [inv_div], sqrt_inv,
      show ((b - m) * √(k / (k + 2))) ^ 3 = (b - m) ^ 3 * √(k / (k + 2)) * √(k / (k + 2)) ^ 2 by ring, s1]
    generalize √(k / (k + 2)) = s at s0 ⊢
    field_simp
    ring

/-- **`V_h` strictly falls as `h` rises**, and is below `(b - m) ^ 2`. -/
theorem widest_falls {b m : ℝ} (hb : m < b) : (∀ h h' : ℝ, h < h' → h' < m → widest b m h' < widest b m h) ∧ ∀ h : ℝ, h < m → 0 < widest b m h ∧ widest b m h < widest b m ⊥ := by
  have d : 0 < b - m := by linarith
  refine ⟨fun h h' h1 h2 => ?_, fun h h1 => ⟨?_, ?_⟩⟩
  · refine mul_lt_mul_of_pos_left ?_ (by positivity)
    rw [div_lt_div_iff₀ (by linarith) (by linarith)]; nlinarith
  · have : 0 < m - h := by linarith
    unfold widest; positivity
  · have h0 : 0 < m - h := by linarith
    change (b - m) ^ 2 * _ < (b - m) ^ 2
    exact mul_lt_of_lt_one_right (by positivity) ((div_lt_one (by linarith)).mpr (by linarith))

/-! ## The Gumbel -/

/-- The Gumbel whose density goes as `e ^ (κ x - μ e ^ (κ x))`, given the window. -/
noncomputable def gumbelLaw (κ μ : ℝ) (a : WithBot ℝ) (b : WithTop ℝ) : Measure ℝ := lawBy (fun x => exp (κ * x - μ * exp (κ * x))) a b

lemma gumbel_begins {κ μ : ℝ} {a : WithBot ℝ} {b : WithTop ℝ} (hκ : 0 < κ) (hμ : 0 < μ) (h : (openWindow a b).Nonempty) :
    Begins (fun x => exp (κ * x - μ * exp (κ * x))) (fun x => κ - μ * κ * exp (κ * x)) a a b := by
  refine ⟨by fun_prop, le_rfl, h, fun x hx h => absurd hx.1 (not_lt.mpr h), fun x _ => exp_pos _, fun x _ => ?_, fun k _ => ?_⟩
  · have a := (hasDerivAt_id x).const_mul κ
    exact ((a.sub (a.exp.const_mul μ)).exp).congr_deriv (by simp only [id, mul_one, Pi.sub_apply]; ring)
  · refine bounded_by_exp (C := 1 + 2 / μ ^ 2) (by fun_prop) hκ (span_meas _ _) (fun x _ => ?_) k
    rw [abs_of_pos (exp_pos _)]
    have E := exp_pos (κ * x)
    rcases le_total 0 x with q | q
    · rw [abs_of_nonneg q, exp_sub, exp_neg, ← div_eq_mul_inv, div_le_div_iff₀ (exp_pos _) E]
      have := quadratic_le_exp_of_nonneg (mul_pos hμ E).le
      have h2 : exp (κ * x) * exp (κ * x) ≤ 2 / μ ^ 2 * exp (μ * exp (κ * x)) := by
        rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity)]; nlinarith [mul_pos hμ E]
      have := exp_pos (μ * exp (κ * x)); linarith
    · rw [abs_of_nonpos q, mul_neg, neg_neg]
      have h2 : exp (κ * x - μ * exp (κ * x)) ≤ exp (κ * x) := exp_le_exp.mpr (by have := mul_pos hμ E; linarith)
      have : 0 < 2 / μ ^ 2 * exp (κ * x) := by positivity
      linarith

end Surpyval.MeasureOffsetMomentsOthers

#print axioms Surpyval.MeasureOffsetMomentsOthers.one_tilt
#print axioms Surpyval.MeasureOffsetMomentsOthers.tilt_from_bot
#print axioms Surpyval.MeasureOffsetMomentsOthers.tilt_mean_rises
#print axioms Surpyval.MeasureOffsetMomentsOthers.rising_numbers
#print axioms Surpyval.MeasureOffsetMomentsOthers.widest_falls
#print axioms Surpyval.MeasureOffsetMomentsOthers.weibull_begins
#print axioms Surpyval.MeasureOffsetMomentsOthers.power_begins
#print axioms Surpyval.MeasureOffsetMomentsOthers.gumbel_begins
