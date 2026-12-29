import Mathlib

/-!
# The chance that a gamma increment is small

`chance k x` is `P(k, x)` of `degradation_joint.rst`, the chance that a `Gamma(k, 1)` is at most `x`. It is continuous,
falls strictly in the shape, is at least 1/2 at `x = k` and above, and (Lemma 5 of the page) falls to 0 at a known rate
where `x < k`.
-/

open Filter Topology Set Real MeasureTheory ProbabilityTheory

namespace Surpyval.DegradationGammaChance

/-- The integrand of the gamma function. -/
noncomputable def dens (k u : ℝ) : ℝ := u ^ (k - 1) * exp (-u)

/-- `P(k, x)`: the chance that a `Gamma(k, 1)` is at most `x`. -/
noncomputable def chance (k x : ℝ) : ℝ := (∫ u in Ioc 0 x, dens k u) / Gamma k

lemma dens_nonneg {k u : ℝ} (hu : 0 ≤ u) : 0 ≤ dens k u := by unfold dens; positivity

lemma dens_pos {k u : ℝ} (hu : 0 < u) : 0 < dens k u := by unfold dens; positivity

lemma dens_measurable (k : ℝ) : Measurable (dens k) := by unfold dens; fun_prop

lemma dens_integrable {k : ℝ} (hk : 0 < k) : IntegrableOn (dens k) (Ioi 0) := by
  have := GammaIntegral_convergent hk
  refine this.congr_fun (fun u _ => ?_) measurableSet_Ioi
  unfold dens; ring

lemma dens_total {k : ℝ} (hk : 0 < k) : ∫ u in Ioi 0, dens k u = Gamma k := by
  rw [Gamma_eq_integral hk]
  refine setIntegral_congr_fun measurableSet_Ioi fun u _ => ?_
  unfold dens; ring

lemma dens_split {k x : ℝ} (hk : 0 < k) (hx : 0 ≤ x) :
    (∫ u in Ioc 0 x, dens k u) + ∫ u in Ioi x, dens k u = Gamma k := by
  rw [← dens_total hk, ← setIntegral_union (Ioc_disjoint_Ioi le_rfl) measurableSet_Ioi
    ((dens_integrable hk).mono_set Ioc_subset_Ioi_self) ((dens_integrable hk).mono_set (Ioi_subset_Ioi hx)),
    Ioc_union_Ioi_eq_Ioi hx]

lemma dens_part_pos {k : ℝ} (hk : 0 < k) {S : Set ℝ} (hS : MeasurableSet S) (h0 : S ⊆ Ioi 0) (hv : volume S ≠ 0) :
    0 < ∫ u in S, dens k u := by
  rw [setIntegral_pos_iff_support_of_nonneg_ae]
  · have : Function.support (dens k) ∩ S = S := by
      refine inter_eq_right.2 fun u hu => (dens_pos (h0 hu)).ne'
    rw [this]; exact pos_iff_ne_zero.2 hv
  · filter_upwards [ae_restrict_mem hS] with u hu using dens_nonneg (h0 hu).le
  · exact (dens_integrable hk).mono_set h0

lemma low_pos {k x : ℝ} (hk : 0 < k) (hx : 0 < x) : 0 < ∫ u in Ioc 0 x, dens k u :=
  dens_part_pos hk measurableSet_Ioc Ioc_subset_Ioi_self (by simp [hx])

lemma up_pos {k x : ℝ} (hk : 0 < k) (hx : 0 ≤ x) : 0 < ∫ u in Ioi x, dens k u :=
  dens_part_pos hk measurableSet_Ioi (Ioi_subset_Ioi hx) (by simp)

lemma chance_pos {k x : ℝ} (hk : 0 < k) (hx : 0 < x) : 0 < chance k x := div_pos (low_pos hk hx) (Gamma_pos_of_pos hk)

lemma chance_lt_one {k x : ℝ} (hk : 0 < k) (hx : 0 ≤ x) : chance k x < 1 := by
  unfold chance
  rw [div_lt_one (Gamma_pos_of_pos hk), ← dens_split hk hx]
  linarith [up_pos hk hx]

/-- What the package takes, the distribution function of a `Gamma(k, b)`, is `chance k (b * x)`. -/
theorem gamma_cdf_eq_chance {k b x : ℝ} (hk : 0 < k) (hb : 0 < b) (hx : 0 ≤ x) :
    cdf (gammaMeasure k b) x = chance k (b * x) := by
  rw [cdf_gammaMeasure_eq_integral hk hb]
  have h1 : ∫ u in Iic x, gammaPDFReal k b u = ∫ u in Ioc 0 x, gammaPDFReal k b u := by
    rw [← integral_indicator measurableSet_Iic, ← integral_indicator measurableSet_Ioc]
    refine integral_congr_ae ?_
    have : ∀ᵐ u : ℝ, u ≠ 0 := by simp [ae_iff]
    filter_upwards [this] with u hu
    by_cases h : u ≤ x
    · by_cases h0 : 0 < u
      · rw [indicator_of_mem (mem_Iic.2 h), indicator_of_mem (mem_Ioc.2 ⟨h0, h⟩)]
      · rw [indicator_of_mem (mem_Iic.2 h), indicator_of_notMem (fun h' : u ∈ Ioc 0 x => h0 h'.1)]
        unfold gammaPDFReal
        rw [ite_eq_right (not_le.2 (lt_of_le_of_ne (not_lt.1 h0) hu))]
    · rw [indicator_of_notMem h, indicator_of_notMem (fun h' : u ∈ Ioc 0 x => h h'.2)]
  have h2 : ∫ u in (0 : ℝ)..x, dens k (b * u) = b⁻¹ • ∫ u in b * 0..b * x, dens k u :=
    intervalIntegral.integral_comp_mul_left _ hb.ne'
  rw [mul_zero, intervalIntegral.integral_of_le hx, intervalIntegral.integral_of_le (by positivity), smul_eq_mul] at h2
  unfold chance
  have h3 : ∫ u in Ioc 0 (b * x), dens k u = b * ∫ u in Ioc 0 x, dens k (b * u) := by
    rw [h2]; field_simp
  rw [h1, h3, mul_div_right_comm, ← integral_const_mul]
  refine setIntegral_congr_fun measurableSet_Ioc fun u hu => ?_
  simp only [gammaPDFReal, dens]
  rw [ite_eq_left hu.1.le, mul_rpow hb.le hu.1.le, rpow_sub_one hb.ne']
  field_simp

/-- `P(k, x)` falls strictly in the shape `k`. -/
theorem gamma_chance_falls {k k' x : ℝ} (hk : 0 < k) (h : k < k') (hx : 0 < x) : chance k' x < chance k x := by
  have hk' := hk.trans h
  have e : ∀ u, 0 < u → dens k' u = u ^ (k' - k) * dens k u := fun u hu => by
    unfold dens
    rw [← mul_assoc, ← rpow_add hu]; congr 2; ring
  have hd : 0 < k' - k := by linarith
  have i1 := (dens_integrable hk).mono_set (Ioc_subset_Ioi_self : Ioc 0 x ⊆ Ioi 0)
  have i1' := (dens_integrable hk').mono_set (Ioc_subset_Ioi_self : Ioc 0 x ⊆ Ioi 0)
  have i2 := (dens_integrable hk).mono_set (Ioi_subset_Ioi hx.le)
  have i2' := (dens_integrable hk').mono_set (Ioi_subset_Ioi hx.le)
  have h1 : ∫ u in Ioc 0 x, dens k' u < x ^ (k' - k) * ∫ u in Ioc 0 x, dens k u := by
    rw [← integral_const_mul, ← sub_pos, ← integral_sub (i1.const_mul _) i1']
    have i3 : IntegrableOn (fun u => x ^ (k' - k) * dens k u - dens k' u) (Ioc 0 x) := (i1.const_mul _).sub i1'
    rw [setIntegral_pos_iff_support_of_nonneg_ae _ i3]
    · have : Ioo 0 x ⊆ Function.support (fun u => x ^ (k' - k) * dens k u - dens k' u) ∩ Ioc 0 x := by
        intro u hu
        refine ⟨?_, hu.1, hu.2.le⟩
        rw [Function.mem_support, e u hu.1, ← sub_mul]
        exact (mul_pos (sub_pos.2 (rpow_lt_rpow hu.1.le hu.2 hd)) (dens_pos hu.1)).ne'
      refine lt_of_lt_of_le ?_ (measure_mono this)
      simp [hx]
    · filter_upwards [ae_restrict_mem measurableSet_Ioc] with u hu
      show 0 ≤ x ^ (k' - k) * dens k u - dens k' u
      rw [e u hu.1, ← sub_mul]
      exact mul_nonneg (sub_nonneg.2 (rpow_le_rpow hu.1.le hu.2 hd.le)) (dens_nonneg hu.1.le)
  have h2 : x ^ (k' - k) * ∫ u in Ioi x, dens k u ≤ ∫ u in Ioi x, dens k' u := by
    rw [← integral_const_mul]
    refine setIntegral_mono_on (i2.const_mul _) i2' measurableSet_Ioi fun u hu => ?_
    have hu : x < u := hu
    rw [e u (hx.trans hu)]
    exact mul_le_mul_of_nonneg_right (rpow_le_rpow hx.le hu.le hd.le) (dens_nonneg (hx.trans hu).le)
  unfold chance
  rw [div_lt_div_iff₀ (Gamma_pos_of_pos hk') (Gamma_pos_of_pos hk), ← dens_split hk hx.le, ← dens_split hk' hx.le]
  have a := low_pos hk hx
  have b := up_pos hk hx.le
  nlinarith [mul_lt_mul_of_pos_right h1 b, mul_le_mul_of_nonneg_left h2 a.le]

lemma chance_anti {k k' x : ℝ} (hk : 0 < k) (h : k ≤ k') (hx : 0 < x) : chance k' x ≤ chance k x := by
  rcases h.eq_or_lt with rfl | h
  · rfl
  · exact (gamma_chance_falls hk h hx).le

lemma chance_mono {k x x' : ℝ} (hk : 0 < k) (h : x ≤ x') : chance k x ≤ chance k x' := by
  unfold chance
  refine div_le_div_of_nonneg_right ?_ (Gamma_pos_of_pos hk).le
  refine setIntegral_mono_set ((dens_integrable hk).mono_set Ioc_subset_Ioi_self) ?_
    (ae_of_all _ (Ioc_subset_Ioc_right h))
  filter_upwards [ae_restrict_mem measurableSet_Ioc] with u hu using dens_nonneg hu.1.le

/-- **Lemma 5** of degradation_joint.rst. If `x < k` then `- log P(k, x) ≥ k (v - 1 - log v)` with `v = x / k`. -/
theorem gamma_chance_small {k x : ℝ} (hx : 0 < x) (h : x < k) :
    k * (x / k - 1 - log (x / k)) ≤ -log (chance k x) := by
  have hk := hx.trans h
  have hr : 0 < k / x := by positivity
  have t := integral_rpow_mul_exp_neg_mul_Ioi hk hr
  have hG := Gamma_pos_of_pos hk
  have hi : IntegrableOn (fun u => u ^ (k - 1) * exp (-(k / x * u))) (Ioi 0) := by
    by_contra hn
    rw [integral_undef hn] at t
    have : 0 < (1 / (k / x)) ^ k * Gamma k := by positivity
    linarith
  have h1 : ∫ u in Ioc 0 x, dens k u ≤ exp (k - x) * ((1 / (k / x)) ^ k * Gamma k) := by
    rw [← t, ← integral_const_mul]
    refine le_trans ?_ (setIntegral_mono_set (hi.const_mul _) ?_ (ae_of_all _ (Ioc_subset_Ioi_self : Ioc 0 x ⊆ Ioi 0)))
    · refine setIntegral_mono_on ((dens_integrable hk).mono_set Ioc_subset_Ioi_self)
        ((hi.mono_set Ioc_subset_Ioi_self).const_mul _) measurableSet_Ioc fun u hu => ?_
      have : exp (-u) ≤ exp (k - x) * exp (-(k / x * u)) := by
        rw [← exp_add, exp_le_exp]
        have : k - x + -(k / x * u) - -u = (k / x - 1) * (x - u) := by field_simp; ring
        have h2 : 0 ≤ (k / x - 1) * (x - u) :=
          mul_nonneg (sub_nonneg.2 ((one_le_div hx).2 h.le)) (sub_nonneg.2 hu.2)
        linarith
      calc dens k u ≤ u ^ (k - 1) * (exp (k - x) * exp (-(k / x * u))) :=
            mul_le_mul_of_nonneg_left this (rpow_nonneg hu.1.le _)
        _ = _ := by ring
    · filter_upwards [ae_restrict_mem measurableSet_Ioi] with u hu
      have hu : 0 < u := hu
      show 0 ≤ _
      positivity
  have h2 : chance k x ≤ exp (k - x) * (x / k) ^ k := by
    unfold chance
    rw [div_le_iff₀ hG, mul_assoc]
    simpa using h1
  have h3 := log_le_log (chance_pos hk hx) h2
  rw [log_mul (exp_pos _).ne' (by positivity), log_exp, log_rpow (by positivity)] at h3
  have : k * (x / k - 1 - log (x / k)) = x - k - k * log (x / k) := by field_simp
  linarith

/-- `P(k, x)` is continuous in the two together. -/
theorem gamma_chance_continuous {k x : ℝ} (hk : 0 < k) (hx : 0 < x) :
    ContinuousAt (fun p : ℝ × ℝ => chance p.1 p.2) (k, x) := by
  have h1 : ContinuousAt (fun p : ℝ × ℝ => ∫ w in Ioc 0 1, w ^ (p.1 - 1) * exp (-(p.2 * w))) (k, x) := by
    refine continuousAt_of_dominated (bound := fun w => w ^ (k / 2 - 1)) ?_ ?_ ?_ ?_
    · exact Eventually.of_forall fun p => by fun_prop
    · have : ∀ᶠ p : ℝ × ℝ in 𝓝 (k, x), k / 2 < p.1 ∧ 0 < p.2 :=
        ((continuous_fst.tendsto (k, x)).eventually (lt_mem_nhds (by simpa using hk))).and
          ((continuous_snd.tendsto (k, x)).eventually (lt_mem_nhds hx))
      filter_upwards [this] with p hp
      filter_upwards [ae_restrict_mem measurableSet_Ioc] with w hw
      rw [norm_mul, norm_of_nonneg (rpow_nonneg hw.1.le _), norm_of_nonneg (exp_pos _).le]
      have a : w ^ (p.1 - 1) ≤ w ^ (k / 2 - 1) := rpow_le_rpow_of_exponent_ge hw.1 hw.2 (by linarith)
      have b : exp (-(p.2 * w)) ≤ 1 := exp_le_one_iff.2 (by nlinarith [mul_pos hp.2 hw.1])
      calc _ ≤ w ^ (k / 2 - 1) * 1 := mul_le_mul a b (exp_pos _).le (rpow_nonneg hw.1.le _)
        _ = _ := mul_one _
    · have := intervalIntegral.intervalIntegrable_rpow' (a := 0) (b := 1) (r := k / 2 - 1) (by linarith)
      rwa [intervalIntegrable_iff_integrableOn_Ioc_of_le zero_le_one] at this
    · filter_upwards [ae_restrict_mem measurableSet_Ioc] with w hw
      have : Continuous fun p : ℝ × ℝ => w ^ (p.1 - 1) :=
        (continuous_const_rpow hw.1.ne').comp (by fun_prop)
      exact (this.mul (by fun_prop)).continuousAt
  have h2 : ContinuousAt (fun p : ℝ × ℝ => p.2 ^ p.1 * (∫ w in Ioc 0 1, w ^ (p.1 - 1) * exp (-(p.2 * w))) / Gamma p.1)
      (k, x) := by
    refine ContinuousAt.div (ContinuousAt.mul ?_ h1) ?_ (Gamma_pos_of_pos hk).ne'
    · exact continuousAt_snd.rpow continuousAt_fst (Or.inl hx.ne')
    · exact ((hasDerivAt_Gamma_of_pos hk).continuousAt).comp_of_eq continuousAt_fst rfl
  refine h2.congr ?_
  have : ∀ᶠ p : ℝ × ℝ in 𝓝 (k, x), 0 < p.2 := (continuous_snd.tendsto (k, x)).eventually (lt_mem_nhds hx)
  filter_upwards [this] with p hp
  unfold chance
  congr 1
  have h2 : ∫ u in (0 : ℝ)..1, dens p.1 (p.2 * u) = p.2⁻¹ • ∫ u in p.2 * 0..p.2 * 1, dens p.1 u :=
    intervalIntegral.integral_comp_mul_left _ hp.ne'
  rw [mul_zero, mul_one, intervalIntegral.integral_of_le zero_le_one, intervalIntegral.integral_of_le hp.le,
    smul_eq_mul] at h2
  have h3 : ∫ u in Ioc 0 p.2, dens p.1 u = p.2 * ∫ u in Ioc 0 1, dens p.1 (p.2 * u) := by rw [h2]; field_simp
  rw [h3, ← integral_const_mul, ← integral_const_mul]
  refine setIntegral_congr_fun measurableSet_Ioc fun u hu => ?_
  simp only [dens]
  rw [mul_rpow hp.le hu.1.le, rpow_sub_one hp.ne']
  field_simp

/-- A `Gamma(k, 1)` is at most its mean with a chance of 1/2 at least. -/
theorem gamma_chance_mean {k : ℝ} (hk : 0 < k) : 1 / 2 ≤ chance k k := by
  -- the part above the mean, folded onto the part below it, `k e^s` onto `k e^(-s)`
  have up : ∫⁻ u in Ioi k, ENNReal.ofReal (dens k u)
      = ∫⁻ s in Ioi 0, ENNReal.ofReal |k * exp s| * ENNReal.ofReal (dens k (k * exp s)) := by
    rw [← lintegral_image_eq_lintegral_abs_deriv_mul (s := Ioi 0) measurableSet_Ioi (f := fun s => k * exp s)
      (fun s _ => ((hasDerivAt_exp s).const_mul k).hasDerivWithinAt)
      (fun a _ b _ h => exp_injective (mul_left_cancel₀ hk.ne' h)) (fun u => ENNReal.ofReal (dens k u))]
    congr 2
    ext u
    constructor
    · intro hu
      have hu : k < u := hu
      refine ⟨log (u / k), log_pos ((one_lt_div hk).2 hu), ?_⟩
      show k * exp (log (u / k)) = u
      rw [exp_log (div_pos (hk.trans hu) hk)]; field_simp
    · rintro ⟨s, hs, rfl⟩
      have hs : 0 < s := hs
      show k < k * exp s
      nlinarith [one_lt_exp_iff.2 hs]
  have low : ∫⁻ u in Ioo 0 k, ENNReal.ofReal (dens k u)
      = ∫⁻ s in Ioi 0, ENNReal.ofReal |k * (exp (-s) * -1)| * ENNReal.ofReal (dens k (k * exp (-s))) := by
    rw [← lintegral_image_eq_lintegral_abs_deriv_mul (s := Ioi 0) measurableSet_Ioi (f := fun s => k * exp (-s))
      (fun s _ => (((hasDerivAt_neg s).exp).const_mul k).hasDerivWithinAt)
      (fun a _ b _ h => neg_injective (exp_injective (mul_left_cancel₀ hk.ne' h))) (fun u => ENNReal.ofReal (dens k u))]
    congr 2
    ext u
    constructor
    · intro hu
      refine ⟨-log (u / k), neg_pos.2 (log_neg (div_pos hu.1 hk) ((div_lt_one hk).2 hu.2)), ?_⟩
      show k * exp (- -log (u / k)) = u
      rw [neg_neg, exp_log (div_pos hu.1 hk)]; field_simp
    · rintro ⟨s, hs, rfl⟩
      have hs : 0 < s := hs
      refine ⟨mul_pos hk (exp_pos _), ?_⟩
      show k * exp (-s) < k
      nlinarith [exp_lt_one_iff.2 (neg_neg_of_pos hs)]
  have h1 : ∫⁻ u in Ioi k, ENNReal.ofReal (dens k u) ≤ ∫⁻ u in Ioo 0 k, ENNReal.ofReal (dens k u) := by
    rw [up, low]
    refine setLIntegral_mono' measurableSet_Ioi fun s hs => ?_
    have hs : 0 < s := hs
    rw [← ENNReal.ofReal_mul (abs_nonneg _), ← ENNReal.ofReal_mul (abs_nonneg _)]
    refine ENNReal.ofReal_le_ofReal ?_
    have form : ∀ r, k * exp r * dens k (k * exp r) = k ^ k * exp (k * r - k * exp r) := by
      intro r
      have hp : 0 < k * exp r := by positivity
      unfold dens
      rw [← mul_assoc, mul_comm (k * exp r), ← rpow_add_one hp.ne', sub_add_cancel, mul_rpow hk.le (exp_pos r).le,
        ← exp_mul, mul_assoc, ← exp_add]
      congr 2; ring
    rw [abs_of_pos (by positivity), form, show |k * (exp (-s) * -1)| = k * exp (-s) by
      rw [mul_neg_one, mul_neg, abs_neg, abs_of_pos (by positivity)], form]
    refine mul_le_mul_of_nonneg_left (exp_le_exp.2 ?_) (rpow_nonneg hk.le _)
    have : 2 * s ≤ exp s - exp (-s) := by
      have := self_le_sinh_iff.2 hs.le
      rw [sinh_eq] at this; linarith
    nlinarith
  have c1 : ∫⁻ u in Ioi k, ENNReal.ofReal (dens k u) = ENNReal.ofReal (∫ u in Ioi k, dens k u) := by
    rw [ofReal_integral_eq_lintegral_ofReal ((dens_integrable hk).mono_set (Ioi_subset_Ioi hk.le))]
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with u hu using dens_nonneg (hk.trans hu).le
  have c2 : ∫⁻ u in Ioo 0 k, ENNReal.ofReal (dens k u) = ENNReal.ofReal (∫ u in Ioc 0 k, dens k u) := by
    rw [ofReal_integral_eq_lintegral_ofReal ((dens_integrable hk).mono_set Ioc_subset_Ioi_self)]
    · exact setLIntegral_congr Ioo_ae_eq_Ioc
    · filter_upwards [ae_restrict_mem measurableSet_Ioc] with u hu using dens_nonneg hu.1.le
  rw [c1, c2, ENNReal.ofReal_le_ofReal_iff (low_pos hk hk).le] at h1
  unfold chance
  rw [le_div_iff₀ (Gamma_pos_of_pos hk), ← dens_split hk hk.le]
  linarith

end Surpyval.DegradationGammaChance

#print axioms Surpyval.DegradationGammaChance.gamma_cdf_eq_chance
#print axioms Surpyval.DegradationGammaChance.gamma_chance_falls
#print axioms Surpyval.DegradationGammaChance.gamma_chance_small
#print axioms Surpyval.DegradationGammaChance.gamma_chance_continuous
#print axioms Surpyval.DegradationGammaChance.gamma_chance_mean
