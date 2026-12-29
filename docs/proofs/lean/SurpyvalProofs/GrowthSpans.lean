import SurpyvalProofs.GrowthRates
import SurpyvalProofs.GrowthCut

/-!
# Growth models: the integrals of the rate on the scale of `z`

For the models of the table of `docs/proofs/growth.rst`. The time from `l` to `r` is a `Span` of the scale `z`: from `lo` (none for a power law from the time 0) to `hi`. The rate is `ρ(z) e^(s z)` there, `ρ = 1`, or `-z` for `YamadaDelayedS` (`rate_span`). `Tm K l r` is the measure with the density `ρ`; `GrowthMeans` has the log of its integral, the mean and the variance of `z` in the shape `s`.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.GrowthSpans

open GrowthMeans GrowthRates GrowthCut

/-- An interval of the scale `z`. -/
structure Span where
  lo : Option ℝ
  hi : ℝ

def Span.set (p : Span) : Set ℝ := match p.lo with
  | none => Iio p.hi
  | some a => Ioo a p.hi

/-- The weight on the scale `z`. -/
noncomputable def rho : Kind → ℝ → ℝ
  | .goel, _ => 1
  | .yamada, z => -z
  | .rayleigh, _ => 1
  | .power, _ => 1
  | .cox, _ => 1

/-- The time from `l` to `r`. -/
noncomputable def span : Kind → ℝ → ℝ → Span
  | .goel, l, r => ⟨some (-r), -l⟩
  | .yamada, l, r => ⟨some (-r), -l⟩
  | .rayleigh, l, r => ⟨some (-r ^ 2 / 2), -l ^ 2 / 2⟩
  | .power, l, r => ⟨if l = 0 then none else some (log l), log r⟩
  | .cox, l, r => ⟨some l, r⟩

lemma Span.meas (p : Span) : MeasurableSet p.set := by
  unfold Span.set; split
  · exact measurableSet_Iio
  · exact measurableSet_Ioo

/-- The measure of the times from `l` to `r`. -/
noncomputable def Tm (K : Kind) (l r : ℝ) : Measure ℝ := (volume.restrict (span K l r).set).withDensity fun z => ENNReal.ofReal (rho K z)

/-- What is asked of an interval of times. -/
def Times (l r : ℝ) : Prop := 0 ≤ l ∧ l < r

lemma rho_meas (K : Kind) : Measurable (rho K) := by cases K <;> first | exact measurable_const | exact measurable_neg

variable {K : Kind} {l r s : ℝ}

/-- The interval has a length, and the weight is not below 0 on it. -/
lemma span_ok (h : Times l r) : (∀ a ∈ (span K l r).lo, a < (span K l r).hi) ∧ ∀ z ∈ (span K l r).set, 0 < rho K z := by
  obtain ⟨h0, h1⟩ := h
  cases K <;> simp only [span, rho, Option.mem_def, Option.some.injEq, forall_eq', Span.set, zero_lt_one, implies_true, and_true]
  · linarith
  · exact ⟨by linarith, fun z hz => by have := hz.2; linarith⟩
  · nlinarith
  · intro a ha
    split_ifs at ha with hl
    have ha : log l = a := Option.some.inj ha
    rw [← ha]; exact log_lt_log (lt_of_le_of_ne h0 (Ne.symm hl)) h1
  · exact h1

/-- An integral in that measure is one with the weight. -/
lemma integral_Tm (h : Times l r) (f : ℝ → ℝ) : ∫ z, f z ∂(Tm K l r) = ∫ z in (span K l r).set, rho K z * f z := by
  unfold Tm
  rw [integral_withDensity_eq_integral_toReal_smul ((rho_meas K).ennreal_ofReal) (Eventually.of_forall fun z => ENNReal.ofReal_lt_top)]
  refine setIntegral_congr_fun (Span.meas _) fun z hz => ?_
  simp only [smul_eq_mul]
  rw [ENNReal.toReal_ofReal ((span_ok h).2 z hz).le]

lemma integrable_Tm (h : Times l r) (f : ℝ → ℝ) : Integrable f (Tm K l r) ↔ IntegrableOn (fun z => rho K z * f z) (span K l r).set := by
  unfold Tm
  rw [integrable_withDensity_iff_integrable_smul' ((rho_meas K).ennreal_ofReal) (Eventually.of_forall fun z => ENNReal.ofReal_lt_top)]
  refine integrableOn_congr_fun (fun z hz => ?_) (Span.meas _)
  simp only [smul_eq_mul]
  rw [ENNReal.toReal_ofReal ((span_ok h).2 z hz).le]

lemma Tm_ne (h : Times l r) : Tm K l r ≠ 0 := by
  intro e
  have a := (withDensity_eq_zero_iff ((rho_meas K).ennreal_ofReal.aemeasurable)).1 e
  have b : ∀ᵐ z ∂(volume.restrict (span K l r).set), False := by
    filter_upwards [a, ae_restrict_mem (Span.meas _)] with z h1 h2
    simp only [Pi.zero_apply, ENNReal.ofReal_eq_zero] at h1
    exact absurd ((span_ok h).2 z h2) (not_lt.2 h1)
  have c : volume.restrict (span K l r).set = 0 := by simpa using b
  rw [Measure.restrict_eq_zero] at c
  have := (span_ok (K := K) h).1
  unfold Span.set at c
  split at c
  · simp at c
  · next a ha => rw [Real.volume_Ioo, ENNReal.ofReal_eq_zero] at c; linarith [this a ha]

/-- No value of `z` has all of it. -/
lemma Tm_spread (h : Times l r) (c : ℝ) : ¬∀ᵐ z ∂(Tm K l r), z = c := by
  intro e
  have ac : ∀ᵐ z ∂(Tm K l r), z ≠ c := by
    refine (withDensity_absolutelyContinuous _ _).ae_le ?_
    refine ae_restrict_of_ae ?_
    simp [ae_iff]
  have : ∀ᵐ z ∂(Tm K l r), False := by filter_upwards [e, ac] with z h1 h2 using h2 h1
  exact Tm_ne h (by simpa using this)

/-- It is finite at every shape of the model, and at 0 too if it is not the power law from the time 0. -/
lemma Tm_fin (h : Times l r) : (∀ s ∈ K.shapes, s ∈ Dm (fun z => z) (Tm K l r)) ∧ ((K = .power → l ≠ 0) → Dm (fun z => z) (Tm K l r) = univ) := by
  have bounded : ∀ a, (span K l r).lo = some a → Dm (fun z => z) (Tm K l r) = univ := fun a ha => by
    have : integrableExpSet (fun z : ℝ => z) (Tm K l r) = univ := by
      refine eq_univ_of_forall fun s => ?_
      show Integrable (fun z => exp (s * z)) (Tm K l r)
      rw [integrable_Tm h]
      have : (span K l r).set = Ioo a (span K l r).hi := by unfold Span.set; rw [ha]
      rw [this]
      refine (ContinuousOn.integrableOn_Icc (a := a) (b := (span K l r).hi) ?_).mono_set Ioo_subset_Icc_self
      cases K <;> simp only [rho] <;> fun_prop
    rw [Dm, this, interior_univ]
  have all : (K = .power → l ≠ 0) → Dm (fun z => z) (Tm K l r) = univ := fun hl => by
    cases K
    · exact bounded _ rfl
    · exact bounded _ rfl
    · exact bounded _ rfl
    · exact bounded (log l) (by simp [span, hl rfl])
    · exact bounded _ rfl
  refine ⟨fun s hs => ?_, all⟩
  by_cases hl : K = .power → l ≠ 0
  · rw [all hl]; trivial
  · push Not at hl
    obtain ⟨hK, hl⟩ := hl
    subst hK
    have sub : Ioi 0 ⊆ integrableExpSet (fun z : ℝ => z) (Tm .power l r) := fun s (hs : 0 < s) => by
      show Integrable (fun z => exp (s * z)) (Tm .power l r)
      rw [integrable_Tm h]
      have : (span .power l r).set = Iio (log r) := by simp [span, Span.set, hl]
      rw [this]
      simp only [rho, one_mul]
      exact (integrableOn_exp_mul_Iic hs _).mono_set Iio_subset_Iic_self
    exact interior_maximal sub isOpen_Ioi hs

/-- **The rate on the scale `z`**: the events from `l` to `r`. -/
theorem rate_span (h : Times l r) (hs : s ∈ K.shapes ∨ (K = .power → l ≠ 0)) : ∫ t in l..r, K.rate s t = it (fun z => z) (Tm K l r) s := by
  rw [it, integral_Tm h]
  obtain ⟨h0, h1⟩ := h
  have toII : ∀ {a b : ℝ} (f : ℝ → ℝ), a ≤ b → ∫ z in Ioo a b, f z = ∫ z in a..b, f z := fun f hab => by
    rw [intervalIntegral.integral_of_le hab, integral_Ioc_eq_integral_Ioo]
  cases K with
  | goel =>
    simp only [span, Span.set, rho, one_mul, Kind.rate, Kind.h, Kind.z]
    rw [toII _ (by linarith), ← intervalIntegral.integral_comp_neg (fun z => exp (s * z))]
  | yamada =>
    simp only [span, Span.set, rho, Kind.rate, Kind.h, Kind.z]
    rw [toII _ (by linarith), ← intervalIntegral.integral_comp_neg (fun z => -z * exp (s * z))]
    simp
  | rayleigh =>
    simp only [span, Span.set, rho, one_mul, Kind.rate, Kind.h, Kind.z]
    rw [toII _ (by nlinarith)]
    have d : ∀ t ∈ uIcc l r, HasDerivAt (fun t : ℝ => -t ^ 2 / 2) (-t) t := fun t _ => by
      refine (((hasDerivAt_pow 2 t).neg).div_const 2).congr_deriv ?_
      norm_num; ring
    have := intervalIntegral.integral_comp_mul_deriv (g := fun z => exp (s * z)) d (by fun_prop) (by fun_prop)
    rw [intervalIntegral.integral_symm (-l ^ 2 / 2), ← this, ← intervalIntegral.integral_neg]
    congr 1; funext t; simp only [Function.comp]; ring
  | power =>
    have hr : 0 < r := by linarith
    simp only [span, Span.set, rho, one_mul, Kind.rate, Kind.h, Kind.z]
    by_cases hl : l = 0
    · have s0 : 0 < s := hs.resolve_right fun h => h rfl hl
      subst hl
      rw [ite_eq_left rfl]; simp only
      have e1 : ∫ t in (0:ℝ)..r, 1 / t * exp (s * log t) = ∫ t in (0:ℝ)..r, t ^ (s - 1) := by
        rw [intervalIntegral.integral_of_le hr.le, intervalIntegral.integral_of_le hr.le]
        refine setIntegral_congr_fun measurableSet_Ioc fun t ht => ?_
        have ht : 0 < t := ht.1
        rw [mul_comm s, ← rpow_def_of_pos ht, rpow_sub_one ht.ne']; field_simp
      rw [e1, integral_rpow (Or.inl (by linarith)), ← integral_Iic_eq_integral_Iio, integral_exp_mul_Iic s0]
      rw [show s - 1 + 1 = s by ring, zero_rpow s0.ne', sub_zero, rpow_def_of_pos hr, mul_comm (log r)]
    · have hl0 : 0 < l := lt_of_le_of_ne h0 (Ne.symm hl)
      rw [ite_eq_right hl]; simp only
      rw [toII _ (log_le_log hl0 h1.le)]
      have pos : ∀ t ∈ uIcc l r, 0 < t := fun t ht => by rw [uIcc_of_le h1.le] at ht; exact hl0.trans_le ht.1
      have d : ∀ t ∈ uIcc l r, HasDerivAt log t⁻¹ t := fun t ht => hasDerivAt_log (pos t ht).ne'
      have := intervalIntegral.integral_comp_mul_deriv (g := fun z => exp (s * z)) d (continuousOn_inv₀.mono fun t ht => (pos t ht).ne') (by fun_prop)
      rw [← this]
      congr 1; funext t; simp only [Function.comp]; ring
  | cox =>
    simp only [span, Span.set, rho, one_mul, Kind.rate, Kind.h, Kind.z]
    rw [toII _ h1.le]

/-- A time in the interval is a place in the span. -/
lemma z_in {x : ℝ} (h : Times l r) (hx : 0 < x ∨ K ≠ .power) (h1 : l ≤ x) (h2 : x ≤ r) : K.z x ≤ (span K l r).hi ∧ ∀ a ∈ (span K l r).lo, a ≤ K.z x := by
  obtain ⟨h0, -⟩ := h
  cases K <;> simp only [Kind.z, span, Option.mem_def, Option.some.injEq, forall_eq']
  · constructor <;> linarith
  · constructor <;> linarith
  · constructor <;> nlinarith
  · have hx := hx.resolve_right (by simp)
    refine ⟨log_le_log hx h2, fun a ha => ?_⟩
    split_ifs at ha with hl
    rw [← Option.some.inj ha]; exact log_le_log (lt_of_le_of_ne h0 (Ne.symm hl)) h1
  · exact ⟨h2, h1⟩

/-- The greatest value of `z` over the times is the upper end. -/
lemma Tm_top (h : Times l r) : (∀ᵐ z ∂(Tm K l r), z ≤ (span K l r).hi) ∧ ∀ c < (span K l r).hi, Tm K l r {z | c < z} ≠ 0 := by
  constructor
  · refine (withDensity_absolutelyContinuous _ _).ae_le ?_
    filter_upwards [ae_restrict_mem (Span.meas _)] with z hz
    unfold Span.set at hz; split at hz
    · exact (show z < _ from hz).le
    · exact hz.2.le
  · intro c hc e
    have e : Tm K l r (Ioi c) = 0 := e
    unfold Tm at e
    rw [withDensity_apply _ measurableSet_Ioi, Measure.restrict_restrict measurableSet_Ioi, lintegral_eq_zero_iff ((rho_meas K).ennreal_ofReal)] at e
    have b : ∀ᵐ z ∂(volume.restrict (Ioi c ∩ (span K l r).set)), False := by
      filter_upwards [e, ae_restrict_mem (measurableSet_Ioi.inter (Span.meas _))] with z h1 h2
      simp only [Pi.zero_apply, ENNReal.ofReal_eq_zero] at h1
      exact absurd ((span_ok h).2 z h2.2) (not_lt.2 h1)
    have c0 : volume.restrict (Ioi c ∩ (span K l r).set) = 0 := by simpa using b
    rw [Measure.restrict_eq_zero] at c0
    have lo := (span_ok (K := K) h).1
    -- there is an interval in it
    obtain ⟨p, hp, hs⟩ : ∃ p < (span K l r).hi, Ioo p (span K l r).hi ⊆ Ioi c ∩ (span K l r).set := by
      unfold Span.set
      split
      · exact ⟨c, hc, fun z hz => ⟨hz.1, hz.2⟩⟩
      · next a ha => exact ⟨max a c, max_lt (lo a ha) hc, fun z hz => ⟨(le_max_right _ _).trans_lt hz.1, (le_max_left _ _).trans_lt hz.1, hz.2⟩⟩
    have := measure_mono_null hs c0
    rw [Real.volume_Ioo, ENNReal.ofReal_eq_zero] at this; linarith

end Surpyval.GrowthSpans

#print axioms Surpyval.GrowthSpans.rate_span
