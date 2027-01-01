import SurpyvalProofs.MeasureWindowMoments
import SurpyvalProofs.MeasureOffsetMomentsSlopes

/-!
# A Weibull with an offset seen through a window: the law and its moments

The definitions of `docs/proofs/moments_offset_windows.rst` and what the proofs need of them. A Weibull has an offset `γ`, a scale `α` and a shape `β`. Its hazard up to the age `x` is
`((x - γ) / α) ^ β`, and 0 up to the offset (`hazard`), and its density is that of the two-parameter Weibull at `x - γ` (`offsetDens`, by `dens` of `Definitions.lean`). The window `(a, b]` can
start at minus infinity (`a = ⊥`) and go on without an end (`b = ⊤`): `span`. `lawGiven` is the law given the window, the conditional law in Mathlib's sense, and `momentGiven k` the integral of
`x ^ k` times the density over the window, over the integral of the density.

* `chance_of_window`: the integral of the density over the window; `dist_given`: the distribution function of the law given the window is the `F` of the page (`distGiven`).
* `moment_is_of_law`: `momentGiven` is the moment of that law.
* `law_by_exponential`: the law is that of `place S` for an Exponential `S` of the mean 1, with `place s = γ + α (H a + lag s) ^ (1 / β)`. Without an end `lag s = s`. So all moments are finite
  (`moment_finite`), and they are integrals of powers of `place` (`moment_by_exponential`).
* `law_continuous`: the distribution function is continuous.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.MeasureOffsetMomentsLaw

open MeasureWindowMeans MeasureWindowMoments

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## The definitions -/

/-- The hazard up to the age `x` of the Weibull with the offset `γ`, the scale `α` and the shape `β`. -/
noncomputable def hazard (γ α β x : ℝ) : ℝ := if x ≤ γ then 0 else ((x - γ) / α) ^ β

/-- The hazard up to the start of a window, 0 at minus infinity. -/
noncomputable def hazardAt (γ α β : ℝ) : WithBot ℝ → ℝ
  | ⊥ => 0
  | (a : ℝ) => hazard γ α β a

/-- The density: 0 up to the offset, and after it that of the two-parameter Weibull at `x - γ`. -/
noncomputable def offsetDens (γ α β x : ℝ) : ℝ := if x ≤ γ then 0 else dens α β (x - γ)

/-- The window `(a, b]`, with `a = ⊥` for one that starts at minus infinity and `b = ⊤` for one without an end. -/
def span (a : WithBot ℝ) (b : WithTop ℝ) : Set ℝ := {x | a < x ∧ (x : WithTop ℝ) ≤ b}

/-- `E[X ^ k | a < X ≤ b]`: the integral of `x ^ k` times the density over the window, over that of the density. -/
noncomputable def momentGiven (γ α β : ℝ) (k : ℕ) (a : WithBot ℝ) (b : WithTop ℝ) : ℝ :=
  (∫ x in span a b, x ^ k * offsetDens γ α β x) / ∫ x in span a b, offsetDens γ α β x

/-- The law of the Weibull with an offset. -/
noncomputable def offsetLaw (γ α β : ℝ) : Measure ℝ := volume.withDensity fun x => ENNReal.ofReal (offsetDens γ α β x)

/-- Its law given the window. -/
noncomputable def lawGiven (γ α β : ℝ) (a : WithBot ℝ) (b : WithTop ℝ) : Measure ℝ := ProbabilityTheory.cond (offsetLaw γ α β) (span a b)

/-- `1 - exp (-(H b - H a))`, 1 without an end. -/
noncomputable def chanceIn (γ α β : ℝ) (a : WithBot ℝ) : WithTop ℝ → ℝ
  | ⊤ => 1
  | (b : ℝ) => 1 - exp (-(hazard γ α β b - hazardAt γ α β a))

/-- The `F` of the page: `(1 - exp (-(H x - H a))) / (1 - exp (-(H b - H a)))`. -/
noncomputable def distGiven (γ α β : ℝ) (a : WithBot ℝ) (b : WithTop ℝ) (x : ℝ) : ℝ := (1 - exp (-(hazard γ α β x - hazardAt γ α β a))) / chanceIn γ α β a b

section One

variable {γ α β : ℝ} {a : WithBot ℝ} {b : WithTop ℝ}

/-- The hazard is `c (x - γ) ^ β` with `c = α ^ (-β)`. -/
theorem hazard_by_rate (hα : 0 < α) (x : ℝ) : hazard γ α β x = if x ≤ γ then 0 else α ^ (-β) * (x - γ) ^ β := by
  unfold hazard
  split_ifs with h
  · rfl
  · rw [div_rpow (by linarith) hα.le, rpow_neg hα.le]; ring

lemma hazard_before {x : ℝ} (h : x ≤ γ) : hazard γ α β x = 0 := ite_eq_left h
lemma hazard_after {x : ℝ} (h : γ < x) : hazard γ α β x = ((x - γ) / α) ^ β := ite_eq_right (not_le.mpr h)

lemma hazard_max (hβ : 0 < β) (x : ℝ) : hazard γ α β x = (max (x - γ) 0 / α) ^ β := by
  rcases le_or_gt x γ with h | h
  · rw [hazard_before h, max_eq_right (by linarith), zero_div, zero_rpow hβ.ne']
  · rw [hazard_after h, max_eq_left (by linarith)]

lemma hazard_nonneg (hα : 0 < α) (hβ : 0 < β) (x : ℝ) : 0 ≤ hazard γ α β x := by rw [hazard_max hβ]; positivity

lemma hazard_cont (hβ : 0 < β) : Continuous (hazard γ α β) := by
  rw [show hazard γ α β = fun x => (max (x - γ) 0 / α) ^ β from funext (hazard_max hβ)]
  exact (by fun_prop : Continuous fun x : ℝ => max (x - γ) 0 / α).rpow_const fun _ => Or.inr hβ.le

lemma hazard_mono (hα : 0 < α) (hβ : 0 < β) : Monotone (hazard γ α β) := fun x y h => by
  rw [hazard_max hβ, hazard_max hβ]
  exact rpow_le_rpow (by positivity) (div_le_div_of_nonneg_right (max_le_max (by linarith) le_rfl) hα.le) hβ.le

lemma hazard_strict (hα : 0 < α) (hβ : 0 < β) {x y : ℝ} (hy : γ < y) (h : x < y) : hazard γ α β x < hazard γ α β y := by
  rw [hazard_max hβ, hazard_max hβ]
  refine rpow_lt_rpow (by positivity) (div_lt_div_of_pos_right ?_ hα) hβ
  rw [max_eq_left (by linarith : (0 : ℝ) ≤ y - γ)]; exact max_lt (by linarith) (by linarith)

lemma hazardAt_nonneg (hα : 0 < α) (hβ : 0 < β) : 0 ≤ hazardAt γ α β a := by
  induction a using WithBot.recBotCoe with
  | bot => exact le_rfl
  | coe a => exact hazard_nonneg hα hβ a

lemma hazardAt_le (hα : 0 < α) (hβ : 0 < β) {x : ℝ} (h : a ≤ x) : hazardAt γ α β a ≤ hazard γ α β x := by
  induction a using WithBot.recBotCoe with
  | bot => exact hazard_nonneg hα hβ x
  | coe a => exact hazard_mono hα hβ (WithBot.coe_le_coe.mp h)

lemma hazardAt_lt (hα : 0 < α) (hβ : 0 < β) {x : ℝ} (hx : γ < x) (h : a < x) : hazardAt γ α β a < hazard γ α β x := by
  induction a using WithBot.recBotCoe with
  | bot => rw [hazard_after hx]; exact rpow_pos_of_pos (div_pos (by linarith) hα) _
  | coe a => exact hazard_strict hα hβ hx (WithBot.coe_lt_coe.mp h)

/-- The window is not empty, and ends after the offset. -/
def Sees (γ : ℝ) (a : WithBot ℝ) (b : WithTop ℝ) : Prop := (γ : WithTop ℝ) < b ∧ (span a b).Nonempty

lemma Sees.lt {c : ℝ} (h : Sees γ a c) : a < c := by
  obtain ⟨x, hx⟩ := h.2
  exact hx.1.trans_le (WithBot.coe_le_coe.mpr (WithTop.coe_le_coe.mp hx.2))

/-- An age in the window and after the offset shows that. -/
lemma sees_of_age {x : ℝ} (h1 : a < x) (h2 : (x : WithTop ℝ) ≤ b) (h3 : γ < x) : Sees γ a b := ⟨(WithTop.coe_lt_coe.mpr h3).trans_le h2, x, h1, h2⟩

/-- **The chance of the window is not 0**: the denominator of the page's `F`. -/
theorem chance_above (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) : 0 < chanceIn γ α β a b ∧ chanceIn γ α β a b ≤ 1 := by
  induction b using WithTop.recTopCoe with
  | top => exact ⟨one_pos, le_rfl⟩
  | coe b =>
    have := hazardAt_lt (γ := γ) (a := a) hα hβ (WithTop.coe_lt_coe.mp h.1) h.lt
    exact ⟨sub_pos.mpr (exp_lt_one_iff.mpr (by linarith)), sub_le_self _ (exp_pos _).le⟩

/-! ## Integrals over a window, moved by the offset -/

/-- The start of the window since the offset, and 0 if that is later. -/
noncomputable def start (γ : ℝ) : WithBot ℝ → ℝ
  | ⊥ => 0
  | (a : ℝ) => max (a - γ) 0

/-- Its end since the offset. -/
noncomputable def stop (γ : ℝ) : WithTop ℝ → WithTop ℝ
  | ⊤ => ⊤
  | (b : ℝ) => ((b - γ : ℝ) : WithTop ℝ)

lemma start_not_below : 0 ≤ start γ a := by
  induction a using WithBot.recBotCoe with
  | bot => exact le_rfl
  | coe a => exact le_max_right _ _

lemma start_before_stop (h : Sees γ a b) : (start γ a : WithTop ℝ) < stop γ b := by
  induction b using WithTop.recTopCoe with
  | top => exact WithTop.coe_lt_top _
  | coe b =>
    have h1 := WithTop.coe_lt_coe.mp h.1
    have h2 := h.lt
    refine WithTop.coe_lt_coe.mpr ?_
    induction a using WithBot.recBotCoe with
    | bot => change (0 : ℝ) < b - γ; linarith
    | coe a => exact max_lt (by have := WithBot.coe_lt_coe.mp h2; linarith) (by linarith)

lemma mem_moved (x : ℝ) : (x ∈ span a b ∧ γ < x) ↔ x - γ ∈ window (start γ a) (stop γ b) := by
  have ha : (a < (x : WithBot ℝ) ∧ γ < x) ↔ start γ a < x - γ := by
    induction a using WithBot.recBotCoe with
    | bot => simp [start]
    | coe a =>
      rw [WithBot.coe_lt_coe]
      change _ ↔ max (a - γ) 0 < x - γ
      rw [max_lt_iff]
      constructor <;> rintro ⟨h1, h2⟩ <;> constructor <;> linarith
  have hb : ((x : WithTop ℝ) ≤ b) ↔ (((x - γ : ℝ) : WithTop ℝ) ≤ stop γ b) := by
    induction b using WithTop.recTopCoe with
    | top => simp [stop]
    | coe b => rw [WithTop.coe_le_coe]; change _ ↔ ((x - γ : ℝ) : WithTop ℝ) ≤ ((b - γ : ℝ) : WithTop ℝ); rw [WithTop.coe_le_coe, sub_le_sub_iff_right]
  constructor
  · rintro ⟨⟨h1, h2⟩, h3⟩; exact ⟨ha.mp ⟨h1, h3⟩, hb.mp h2⟩
  · rintro ⟨h1, h2⟩; obtain ⟨h3, h4⟩ := ha.mpr h1; exact ⟨⟨h3, hb.mpr h2⟩, h4⟩

lemma span_meas (a : WithBot ℝ) (b : WithTop ℝ) : MeasurableSet (span a b) := by
  have h1 : MeasurableSet {x : ℝ | a < x} := by
    induction a using WithBot.recBotCoe with
    | bot => simp [WithBot.bot_lt_coe]
    | coe a => simp only [WithBot.coe_lt_coe]; exact measurableSet_Ioi
  have h2 : MeasurableSet {x : ℝ | (x : WithTop ℝ) ≤ b} := by
    induction b using WithTop.recTopCoe with
    | top => simp
    | coe b => simp only [WithTop.coe_le_coe]; exact measurableSet_Iic
  exact h1.inter h2

/-- `f` after the offset, by the time since it, and 0 before. -/
noncomputable def since (γ : ℝ) (f : ℝ → ℝ) (x : ℝ) : ℝ := if x ≤ γ then 0 else f (x - γ)

lemma indicator_moved (f : ℝ → ℝ) (x : ℝ) : (span a b).indicator (since γ f) x = (window (start γ a) (stop γ b)).indicator f (x - γ) := by
  by_cases h : x - γ ∈ window (start γ a) (stop γ b)
  · have k := (mem_moved x).mpr h
    rw [indicator_of_mem h, indicator_of_mem k.1, since, ite_eq_right (not_le.mpr k.2)]
  · rw [indicator_of_notMem h]
    by_cases q : x ∈ span a b
    · rw [indicator_of_mem q, since, ite_eq_left (not_lt.mp fun k => h ((mem_moved x).mp ⟨q, k⟩))]
    · rw [indicator_of_notMem q]

lemma integral_moved (f : ℝ → ℝ) : ∫ x in span a b, since γ f x = ∫ y in window (start γ a) (stop γ b), f y := by
  rw [← integral_indicator (span_meas a b), ← integral_indicator (window_meas _ _), ← integral_sub_right_eq_self ((window (start γ a) (stop γ b)).indicator f) γ]
  exact integral_congr_ae (Eventually.of_forall fun x => indicator_moved f x)

lemma integrable_moved {f : ℝ → ℝ} (h : IntegrableOn f (window (start γ a) (stop γ b))) : IntegrableOn (since γ f) (span a b) := by
  rw [← integrable_indicator_iff (span_meas a b)]
  exact (((integrable_indicator_iff (window_meas _ _)).mpr h).comp_sub_right γ).congr (Eventually.of_forall fun x => (indicator_moved f x).symm)

lemma dens_since : offsetDens γ α β = since γ (dens α β) := rfl

lemma start_hazard (hβ : 0 < β) : (start γ a / α) ^ β = hazardAt γ α β a := by
  induction a using WithBot.recBotCoe with
  | bot => change (0 / α) ^ β = 0; rw [zero_div, zero_rpow hβ.ne']
  | coe a => exact (hazard_max hβ a).symm

/-- **The chance of a window** is `exp (-H a) - exp (-H b)`. -/
theorem chance_of_window (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) : ∫ x in span a b, offsetDens γ α β x = exp (-hazardAt γ α β a) * chanceIn γ α β a b := by
  rw [dens_since, integral_moved, chance_eq hα hβ start_not_below (start_before_stop h), MeasureWindowSquares.weibull, start_hazard hβ]
  obtain ⟨h1, -⟩ := h
  induction b using WithTop.recTopCoe with
  | top => change 1 - (1 - _) = _ * 1; ring
  | coe b =>
    have h1 := WithTop.coe_lt_coe.mp h1
    change MeasureWindowSquares.weibull α β (b - γ) - _ = _ * (1 - _)
    rw [MeasureWindowSquares.weibull, ← hazard_after h1, mul_sub, ← exp_add]; ring_nf

lemma dens_meas (γ α β : ℝ) : Measurable (offsetDens γ α β) := by
  refine Measurable.ite measurableSet_Iic measurable_const ?_
  unfold dens; fun_prop

lemma dens_nonneg (hα : 0 < α) (hβ : 0 < β) (x : ℝ) : 0 ≤ offsetDens γ α β x := by
  unfold offsetDens
  split_ifs with h
  · exact le_rfl
  · have : 0 < x - γ := by linarith
    unfold dens; positivity

lemma dens_integrable (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) : IntegrableOn (offsetDens γ α β) (span a b) := by
  refine integrable_moved ?_
  have := (MeasureWindowWeibull.fits (rpow_pos_of_pos hα (-β)) hβ (start_not_below (γ := γ) (a := a)) (start_before_stop h) 0).dens
  refine this.congr_fun (fun x hx => ?_) (window_meas _ _)
  simp only [pow_zero, one_mul]
  exact (dens_rate hα ((start_not_below (γ := γ) (a := a)).trans_lt hx.1)).symm

/-- The integral up to an age in the window. -/
lemma chance_upto (hα : 0 < α) (hβ : 0 < β) {x : ℝ} (hx : a ≤ x) : ∫ y in span a x, offsetDens γ α β y = exp (-hazardAt γ α β a) * (1 - exp (-(hazard γ α β x - hazardAt γ α β a))) ∧
    IntegrableOn (offsetDens γ α β) (span a x) := by
  by_cases h : γ < x ∧ a < x
  · have s : Sees γ a x := sees_of_age h.2 le_rfl h.1
    exact ⟨chance_of_window hα hβ s, dens_integrable hα hβ s⟩
  · have e : hazard γ α β x = hazardAt γ α β a := by
      rcases le_or_gt x γ with q | q
      · refine le_antisymm ?_ (hazardAt_le hα hβ hx)
        rw [hazard_before q]; exact hazardAt_nonneg hα hβ
      · have : a = x := le_antisymm hx (not_lt.mp fun k => h ⟨q, k⟩)
        rw [this]; rfl
    have z : EqOn (offsetDens γ α β) (fun _ => 0) (span a x) := fun y hy => by
      have y1 := WithTop.coe_le_coe.mp hy.2
      rcases le_or_gt x γ with q | q
      · exact ite_eq_left (y1.trans q)
      · exact absurd ⟨q, hy.1.trans_le (WithBot.coe_le_coe.mpr y1)⟩ h
    refine ⟨?_, integrableOn_zero.congr_fun z.symm (span_meas _ _)⟩
    rw [setIntegral_congr_fun (span_meas _ _) z, e]; simp

lemma law_of_set {S : Set ℝ} (hα : 0 < α) (hβ : 0 < β) (hS : MeasurableSet S) (hi : IntegrableOn (offsetDens γ α β) S) :
    offsetLaw γ α β S = ENNReal.ofReal (∫ x in S, offsetDens γ α β x) := by
  rw [offsetLaw, withDensity_apply _ hS, ofReal_integral_eq_lintegral_ofReal hi (Eventually.of_forall fun x => dens_nonneg hα hβ x)]

lemma window_mass (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) : 0 < ∫ x in span a b, offsetDens γ α β x := by
  rw [chance_of_window hα hβ h]; exact mul_pos (exp_pos _) (chance_above hα hβ h).1

theorem law_is_probability (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) : IsProbabilityMeasure (lawGiven γ α β a b) := by
  have e := law_of_set hα hβ (span_meas a b) (dens_integrable hα hβ h)
  exact cond_isProbabilityMeasure_of_finite (by rw [e]; exact (ENNReal.ofReal_pos.mpr (window_mass hα hβ h)).ne') (by rw [e]; exact ENNReal.ofReal_ne_top)

/-- The chance of a set under the law given the window. -/
lemma law_real (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) {T : Set ℝ} (hT : MeasurableSet T) :
    (lawGiven γ α β a b).real T = (∫ x in span a b ∩ T, offsetDens γ α β x) / ∫ x in span a b, offsetDens γ α β x := by
  have i := dens_integrable hα hβ h
  rw [lawGiven, Measure.real, cond_apply (span_meas a b), law_of_set hα hβ (span_meas a b) i, law_of_set hα hβ ((span_meas a b).inter hT) (i.mono_set inter_subset_left),
    ENNReal.toReal_mul, ENNReal.toReal_inv, ENNReal.toReal_ofReal (window_mass hα hβ h).le,
    ENNReal.toReal_ofReal (setIntegral_nonneg ((span_meas a b).inter hT) fun x _ => dens_nonneg hα hβ x)]
  ring

/-- **The distribution function of the law given the window** is that of the page, and 0 up to the window and 1 after it. -/
theorem dist_given (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) (x : ℝ) : cdf (lawGiven γ α β a b) x =
    if (x : WithBot ℝ) < a then 0 else if b < x then 1 else distGiven γ α β a b x := by
  have := law_is_probability hα hβ h
  rw [cdf_eq_real, law_real hα hβ h measurableSet_Iic]
  have m := (window_mass hα hβ h).ne'
  split_ifs with h1 h2
  · have : span a b ∩ Iic x = ∅ := by
      ext y
      simp only [mem_inter_iff, mem_Iic, mem_empty_iff_false, iff_false, not_and]
      exact fun hy hyx => absurd (hy.1.trans_le (WithBot.coe_le_coe.mpr hyx)) (not_lt.mpr h1.le)
    rw [this]; simp
  · have : span a b ∩ Iic x = span a b := inter_eq_left.mpr fun y hy => WithTop.coe_le_coe.mp (hy.2.trans h2.le)
    rw [this, div_self m]
  · have : span a b ∩ Iic x = span a x := by
      ext y
      simp only [mem_inter_iff, mem_Iic, span, mem_ofPred_eq, WithTop.coe_le_coe]
      exact ⟨fun k => ⟨k.1.1, k.2⟩, fun k => ⟨⟨k.1, (WithTop.coe_le_coe.mpr k.2).trans (not_lt.mp h2)⟩, k.2⟩⟩
    rw [this, (chance_upto hα hβ (not_lt.mp h1)).1, chance_of_window hα hβ h, distGiven, mul_div_mul_left _ _ (exp_pos _).ne']

/-- **The moments are those of the law.** -/
theorem moment_is_of_law (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) (k : ℕ) : momentGiven γ α β k a b = ∫ x, x ^ k ∂lawGiven γ α β a b := by
  have i := dens_integrable hα hβ h
  have e : ∫ x in span a b, x ^ k ∂offsetLaw γ α β = ∫ x in span a b, x ^ k * offsetDens γ α β x := by
    rw [offsetLaw, restrict_withDensity (span_meas a b), integral_withDensity_eq_integral_toReal_smul (dens_meas γ α β).ennreal_ofReal
      (Eventually.of_forall fun x => ENNReal.ofReal_lt_top)]
    refine integral_congr_ae (Eventually.of_forall fun x => ?_)
    simp only [smul_eq_mul]
    rw [ENNReal.toReal_ofReal (dens_nonneg hα hβ x), mul_comm]
  rw [lawGiven, ProbabilityTheory.cond, integral_smul_measure, e, law_of_set hα hβ (span_meas a b) i, ENNReal.toReal_inv, ENNReal.toReal_ofReal (window_mass hα hβ h).le,
    momentGiven, smul_eq_mul]
  ring

/-- A law without atoms has a continuous distribution function. -/
lemma cdf_of_no_atoms (μ : Measure ℝ) [IsProbabilityMeasure μ] (h : ∀ x, μ {x} = 0) : Continuous (cdf μ) := by
  rw [continuous_iff_continuousAt]
  intro x
  rw [(monotone_cdf μ).continuousAt_iff_leftLim_eq_rightLim, (cdf μ).rightLim_eq]
  refine le_antisymm ((monotone_cdf μ).leftLim_le le_rfl) ?_
  have := (cdf μ).measure_singleton x
  rw [measure_cdf, h x] at this
  have := ENNReal.ofReal_eq_zero.mp this.symm
  linarith

theorem law_continuous (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) : Continuous (cdf (lawGiven γ α β a b)) := by
  have := law_is_probability hα hβ h
  have ac : lawGiven γ α β a b ≪ volume := (cond_absolutelyContinuous (μ := offsetLaw γ α β) (s := span a b)).trans (withDensity_absolutelyContinuous _ _)
  exact cdf_of_no_atoms _ fun x => ac (Real.volume_singleton (a := x))

end One

end Surpyval.MeasureOffsetMomentsLaw

#print axioms Surpyval.MeasureOffsetMomentsLaw.dist_given
#print axioms Surpyval.MeasureOffsetMomentsLaw.moment_is_of_law
#print axioms Surpyval.MeasureOffsetMomentsLaw.law_continuous
