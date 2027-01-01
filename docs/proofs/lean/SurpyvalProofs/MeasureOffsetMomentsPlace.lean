import SurpyvalProofs.MeasureOffsetMomentsLaw

/-!
# The age of a Weibull with an offset, given its window, by an Exponential

For `docs/proofs/moments_offset_windows.rst`. Let `S` be an Exponential of the mean 1. Given the window `(a, b]` the age of a Weibull with the offset `γ`, the scale `α` and the shape `β` has the law
of `place S`, where `place s = γ + α (H a + lag s) ^ (1 / β)` and `lag s = -log (1 - p (1 - exp (-s)))`, with `p` the chance `1 - exp (-(H b - H a))`. In a window without an end `p = 1` and
`lag s = s`: `S` is then the hazard from the entry to the failure.

* `law_by_exponential`: so it is. `moment_by_exponential`: the moments given the window are integrals of powers of `place`; `moment_finite`: all are finite.
* `exp_integral`: an integral over the law of `S` is that of the function times `exp (-s)` from 0 on. `growth_integrable`: it is finite for what grows no faster than a power.
* `moment_limit`: limits of such integrals, by dominated convergence.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.MeasureOffsetMomentsPlace

open MeasureOffsetMomentsLaw

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## The Exponential of the mean 1 -/

/-- The law of `S`. -/
noncomputable abbrev expo : Measure ℝ := expMeasure 1

instance expo_probability : IsProbabilityMeasure expo := isProbabilityMeasure_expMeasure one_pos

lemma expo_cdf (x : ℝ) : cdf expo x = if 0 ≤ x then 1 - exp (-x) else 0 := by rw [cdf_expMeasure_eq one_pos]; simp

lemma expo_upto {x : ℝ} (h : 0 ≤ x) : expo.real (Iic x) = 1 - exp (-x) := by rw [← cdf_eq_real, expo_cdf, ite_eq_left h]

lemma expo_after : ∀ᵐ s ∂expo, 0 < s := by
  have : expo.real (Iic 0) = 0 := by rw [expo_upto le_rfl]; simp
  rw [ae_iff]
  have e : {s : ℝ | ¬0 < s} = Iic 0 := by ext s; simp
  rw [e]; exact (measureReal_eq_zero_iff).mp this

lemma expo_density : expo = volume.withDensity fun s => ENNReal.ofReal ((Ioi (0 : ℝ)).indicator (fun s => exp (-s)) s) := by
  have : expo = volume.withDensity (exponentialPDF 1) := rfl
  rw [this]
  refine withDensity_congr_ae ?_
  have h0 : ∀ᵐ s : ℝ, s ≠ 0 := compl_mem_ae_iff.mpr (measure_singleton 0)
  filter_upwards [h0] with s hs
  rw [exponentialPDF_eq]
  rcases lt_or_gt_of_ne hs with h | h
  · rw [indicator_of_notMem (by simpa using h.le), ite_eq_right (not_le.mpr h)]
  · rw [indicator_of_mem (by simpa using h), ite_eq_left h.le]; simp

/-- An integral over the law of `S`. -/
theorem exp_integral (f : ℝ → ℝ) : ∫ s, f s ∂expo = ∫ s in Ioi 0, f s * exp (-s) := by
  have m : Measurable fun s => (Ioi (0 : ℝ)).indicator (fun s => exp (-s)) s := (by fun_prop : Measurable fun s : ℝ => exp (-s)).indicator measurableSet_Ioi
  rw [expo_density, integral_withDensity_eq_integral_toReal_smul m.ennreal_ofReal (Eventually.of_forall fun x => ENNReal.ofReal_lt_top), ← integral_indicator measurableSet_Ioi]
  refine integral_congr_ae (Eventually.of_forall fun s => ?_)
  by_cases h : s ∈ Ioi (0 : ℝ)
  · simp only [indicator_of_mem h, smul_eq_mul]; rw [ENNReal.toReal_ofReal (exp_pos _).le, mul_comm]
  · simp [indicator_of_notMem h]

theorem exp_integrable (f : ℝ → ℝ) : Integrable f expo ↔ IntegrableOn (fun s => f s * exp (-s)) (Ioi 0) := by
  have m : Measurable fun s => (Ioi (0 : ℝ)).indicator (fun s => exp (-s)) s := (by fun_prop : Measurable fun s : ℝ => exp (-s)).indicator measurableSet_Ioi
  rw [expo_density, integrable_withDensity_iff_integrable_smul' m.ennreal_ofReal (Eventually.of_forall fun x => ENNReal.ofReal_lt_top), ← integrable_indicator_iff measurableSet_Ioi]
  refine integrable_congr (Eventually.of_forall fun s => ?_)
  by_cases h : s ∈ Ioi (0 : ℝ)
  · simp only [indicator_of_mem h, smul_eq_mul]; rw [ENNReal.toReal_ofReal (exp_pos _).le, mul_comm]
  · simp [indicator_of_notMem h]

lemma expo_pow (n : ℕ) : Integrable (fun s : ℝ => s ^ n) expo := by
  rw [exp_integrable]
  refine (Real.GammaIntegral_convergent (s := n + 1) (by positivity)).congr_fun (fun s hs => ?_) measurableSet_Ioi
  simp only [add_sub_cancel_right, rpow_natCast]; ring

/-- What grows no faster than a power has an integral. -/
theorem growth_integrable {f : ℝ → ℝ} (hf : AEStronglyMeasurable f expo) {C q : ℝ} (h : ∀ s, 0 < s → |f s| ≤ C * (1 + s) ^ q) : Integrable f expo := by
  obtain ⟨n, hn⟩ := exists_nat_ge q
  have P : Integrable (fun s : ℝ => (1 + s) ^ n) expo := by
    simp only [add_pow, one_pow, one_mul]
    exact integrable_finsetSum _ fun i _ => (expo_pow _).mul_const _
  refine (P.const_mul |C|).mono' hf ?_
  filter_upwards [expo_after] with s hs
  refine (h s hs).trans ?_
  have a : (1 + s) ^ q ≤ (1 + s) ^ n := by rw [← rpow_natCast]; exact rpow_le_rpow_of_exponent_le (by linarith) hn
  have b : 0 ≤ (1 + s) ^ q := rpow_nonneg (by linarith) q
  calc C * (1 + s) ^ q ≤ |C| * (1 + s) ^ q := mul_le_mul_of_nonneg_right (le_abs_self C) b
    _ ≤ _ := mul_le_mul_of_nonneg_left a (abs_nonneg C)

/-- **Dominated convergence** for the moments of functions of `S`. -/
theorem moment_limit {τ : Type*} {l : Filter τ} [l.IsCountablyGenerated] {R : τ → ℝ → ℝ} {R₀ B : ℝ → ℝ} (k : ℕ) (hm : ∀ᶠ p in l, AEStronglyMeasurable (R p) expo)
    (hB : ∀ᶠ p in l, ∀ s, 0 < s → |R p s| ≤ B s) (hi : Integrable (fun s => B s ^ k) expo) (hl : ∀ s, 0 < s → Tendsto (fun p => R p s) l (𝓝 (R₀ s))) :
    Tendsto (fun p => ∫ s, R p s ^ k ∂expo) l (𝓝 (∫ s, R₀ s ^ k ∂expo)) := by
  refine tendsto_integral_filter_of_dominated_convergence _ ?_ ?_ hi ?_
  · filter_upwards [hm] with p hp using hp.pow k
  · filter_upwards [hB] with p hp
    filter_upwards [expo_after] with s hs
    rw [norm_pow, Real.norm_eq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hp s hs) k
  · filter_upwards [expo_after] with s hs using (hl s hs).pow k

lemma growth_pow {C q : ℝ} (k : ℕ) : Integrable (fun s : ℝ => (C * (1 + s) ^ q) ^ k) expo := by
  refine growth_integrable (C := |C| ^ k) (q := q * k) ?_ fun s hs => ?_
  · exact ((((measurable_const.add measurable_id).pow_const q).const_mul C).pow_const k).aestronglyMeasurable
  · rw [mul_pow, abs_mul, abs_pow, rpow_mul (by linarith), rpow_natCast, abs_of_nonneg (show (0 : ℝ) ≤ ((1 + s) ^ q) ^ k by positivity)]

/-! ## The age by the Exponential -/

/-- `-log (1 - p (1 - exp (-s)))`: for `p = 1` it is `s`. -/
noncomputable def lag (p s : ℝ) : ℝ := -log (1 - p * (1 - exp (-s)))

lemma lag_one (s : ℝ) : lag 1 s = s := by simp [lag]

lemma lag_inside {p s : ℝ} (hp : p ≤ 1) (hs : 0 ≤ s) : exp (-s) ≤ 1 - p * (1 - exp (-s)) := by
  have : 0 ≤ 1 - exp (-s) := by rw [sub_nonneg, exp_le_one_iff]; linarith
  nlinarith

lemma lag_le {p s : ℝ} (hp : p ≤ 1) (hs : 0 ≤ s) : lag p s ≤ s := by
  have := log_le_log (exp_pos _) (lag_inside hp hs)
  rw [log_exp] at this; unfold lag; linarith

lemma lag_pos {p s : ℝ} (h0 : 0 < p) (hp : p ≤ 1) (hs : 0 < s) : 0 < lag p s := by
  have a : 0 < 1 - exp (-s) := by rw [sub_pos, exp_lt_one_iff]; linarith
  have b := (exp_pos _).trans_le (lag_inside hp hs.le)
  have := log_neg b (by nlinarith)
  unfold lag; linarith

lemma lag_strict {p s s' : ℝ} (h0 : 0 < p) (hp : p ≤ 1) (hs : 0 ≤ s) (h : s < s') : lag p s < lag p s' := by
  have b := (exp_pos _).trans_le (lag_inside hp (hs.trans h.le))
  have a := exp_lt_exp.mpr (neg_lt_neg h)
  have := log_lt_log b (show 1 - p * (1 - exp (-s')) < 1 - p * (1 - exp (-s)) by nlinarith)
  unfold lag; linarith

lemma lag_meas (p : ℝ) : Measurable (lag p) := by unfold lag; fun_prop

/-- **The age** with the hazard `H a + lag s`. -/
noncomputable def place (γ α β : ℝ) (a : WithBot ℝ) (b : WithTop ℝ) (s : ℝ) : ℝ := γ + α * (hazardAt γ α β a + lag (chanceIn γ α β a b) s) ^ (1 / β)

section One

variable {γ α β : ℝ} {a : WithBot ℝ} {b : WithTop ℝ}

lemma place_endless (s : ℝ) : place γ α β a ⊤ s = γ + α * (hazardAt γ α β a + s) ^ (1 / β) := by rw [place, show chanceIn γ α β a ⊤ = 1 from rfl, lag_one]

lemma place_meas (γ α β : ℝ) (a : WithBot ℝ) (b : WithTop ℝ) : Measurable (place γ α β a b) := by
  have := lag_meas (chanceIn γ α β a b)
  unfold place; fun_prop

lemma place_strict (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) {s s' : ℝ} (hs : 0 ≤ s) (hss : s < s') : place γ α β a b s < place γ α β a b s' := by
  obtain ⟨p0, p1⟩ := chance_above hα hβ h
  have a0 := hazardAt_nonneg (γ := γ) (a := a) hα hβ
  have l0 : 0 ≤ lag (chanceIn γ α β a b) s := by
    rcases hs.eq_or_lt with rfl | hs
    · simp [lag]
    · exact (lag_pos p0 p1 hs).le
  have := rpow_lt_rpow (by linarith) (add_lt_add_right (lag_strict p0 p1 hs hss) (hazardAt γ α β a)) (one_div_pos.mpr hβ)
  unfold place
  have := mul_lt_mul_of_pos_left this hα
  linarith

/-- No faster than a power. -/
lemma place_growth (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) {s : ℝ} (hs : 0 < s) :
    |place γ α β a b s| ≤ (|γ| + α * (hazardAt γ α β a + 1) ^ (1 / β)) * (1 + s) ^ (1 / β) := by
  obtain ⟨p0, p1⟩ := chance_above hα hβ h
  have a0 := hazardAt_nonneg (γ := γ) (a := a) hα hβ
  have l0 := (lag_pos p0 p1 hs).le
  have l1 := lag_le p1 hs.le
  have t0 := (one_div_pos.mpr hβ).le
  set H := hazardAt γ α β a
  have k1 : (H + lag (chanceIn γ α β a b) s) ^ (1 / β) ≤ (H + 1) ^ (1 / β) * (1 + s) ^ (1 / β) := by
    rw [← mul_rpow (by linarith) (by linarith)]
    exact rpow_le_rpow (by linarith) (by nlinarith) t0
  have k2 : 1 ≤ (1 + s) ^ (1 / β) := one_le_rpow (by linarith) t0
  have k3 : 0 ≤ α * (H + lag (chanceIn γ α β a b) s) ^ (1 / β) := mul_nonneg hα.le (rpow_nonneg (by linarith) _)
  calc |place γ α β a b s| ≤ |γ| + |α * (H + lag (chanceIn γ α β a b) s) ^ (1 / β)| := abs_add_le _ _
    _ ≤ |γ| * (1 + s) ^ (1 / β) + α * ((H + 1) ^ (1 / β) * (1 + s) ^ (1 / β)) := by
      rw [abs_of_nonneg k3]
      exact add_le_add (le_mul_of_one_le_right (abs_nonneg γ) k2) (mul_le_mul_of_nonneg_left k1 hα.le)
    _ = _ := by ring

lemma place_pow (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) (k : ℕ) : Integrable (fun s => place γ α β a b s ^ k) expo := by
  refine (growth_pow (C := |γ| + α * (hazardAt γ α β a + 1) ^ (1 / β)) (q := 1 / β) k).mono' ((place_meas γ α β a b).pow_const k).aestronglyMeasurable ?_
  filter_upwards [expo_after] with s hs
  rw [norm_pow, Real.norm_eq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (place_growth hα hβ h hs) k

lemma place_after (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) {s : ℝ} (hs : 0 < s) : γ < place γ α β a b s ∧ a < (place γ α β a b s : ℝ) := by
  obtain ⟨p0, p1⟩ := chance_above hα hβ h
  have a0 := hazardAt_nonneg (γ := γ) (a := a) hα hβ
  have l0 := lag_pos p0 p1 hs
  have g : γ < place γ α β a b s := by
    have : 0 < α * (hazardAt γ α β a + lag (chanceIn γ α β a b) s) ^ (1 / β) := mul_pos hα (rpow_pos_of_pos (by linarith) _)
    unfold place; linarith
  refine ⟨g, ?_⟩
  induction a using WithBot.recBotCoe with
  | bot => exact WithBot.bot_lt_coe _
  | coe a =>
    refine WithBot.coe_lt_coe.mpr ?_
    rcases le_or_gt a γ with q | q
    · exact q.trans_lt g
    have e : a = γ + α * (hazard γ α β a) ^ (1 / β) := by
      rw [hazard_after q, ← rpow_mul (div_pos (by linarith) hα).le, mul_one_div_cancel hβ.ne', rpow_one]; field_simp; ring
    have := rpow_lt_rpow (hazard_nonneg (γ := γ) hα hβ a) (lt_add_of_pos_right _ l0) (one_div_pos.mpr hβ)
    have := mul_lt_mul_of_pos_left this hα
    unfold place
    change a < γ + α * (hazard γ α β a + lag (chanceIn γ α β a b) s) ^ (1 / β)
    linarith

/-- When the age is no more than `x`, for an `x` in the window or at its end. -/
lemma place_le_iff (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) {x : ℝ} (hx : γ ≤ x) {s : ℝ} (hs : 0 < s) :
    place γ α β a b s ≤ x ↔ 1 - exp (-s) ≤ distGiven γ α β a b x := by
  obtain ⟨p0, p1⟩ := chance_above hα hβ h
  have a0 := hazardAt_nonneg (γ := γ) (a := a) hα hβ
  have l0 := lag_pos p0 p1 hs
  have i := (exp_pos _).trans_le (lag_inside p1 hs.le)
  have e : hazard γ α β x = ((x - γ) / α) ^ β := by rw [hazard_max hβ, max_eq_left (by linarith)]
  have x0 : 0 ≤ (x - γ) / α := div_nonneg (by linarith) hα.le
  have s1 : place γ α β a b s ≤ x ↔ (hazardAt γ α β a + lag (chanceIn γ α β a b) s) ^ (1 / β) ≤ (x - γ) / α := by
    unfold place; rw [le_div_iff₀' hα]; constructor <;> intro <;> linarith
  have s2 : (hazardAt γ α β a + lag (chanceIn γ α β a b) s) ^ (1 / β) ≤ (x - γ) / α ↔ hazardAt γ α β a + lag (chanceIn γ α β a b) s ≤ hazard γ α β x := by
    rw [e, one_div, rpow_inv_le_iff_of_pos (by linarith) x0 hβ]
  rw [s1, s2, distGiven, le_div_iff₀ p0]
  have s3 : hazardAt γ α β a + lag (chanceIn γ α β a b) s ≤ hazard γ α β x ↔ -(hazard γ α β x - hazardAt γ α β a) ≤ log (1 - chanceIn γ α β a b * (1 - exp (-s))) := by
    unfold lag; constructor <;> intro <;> linarith
  rw [s3, le_log_iff_exp_le i]
  constructor <;> intro <;> linarith

lemma chance_of_less {F : ℝ} (h0 : 0 ≤ F) (h1 : F ≤ 1) : expo.real {s | 1 - exp (-s) ≤ F} = F := by
  rcases h1.eq_or_lt with rfl | h1
  · have : {s : ℝ | 1 - exp (-s) ≤ 1} = univ := eq_univ_of_forall fun s => by have := exp_pos (-s); simp only [mem_ofPred_eq]; linarith
    rw [this]; simp
  · have p : 0 < 1 - F := by linarith
    have : {s : ℝ | 1 - exp (-s) ≤ F} = Iic (-log (1 - F)) := by
      ext s
      simp only [mem_ofPred_eq, mem_Iic]
      rw [le_neg, log_le_iff_le_exp p]; constructor <;> intro <;> linarith
    rw [this, expo_upto (by have := log_nonpos p.le (by linarith); linarith), neg_neg, exp_log p]; ring

/-- **The law given the window is that of `place S`.** -/
theorem law_by_exponential (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) : lawGiven γ α β a b = expo.map (place γ α β a b) := by
  have i1 := law_is_probability hα hβ h
  have m := place_meas γ α β a b
  have i2 : IsProbabilityMeasure (expo.map (place γ α β a b)) := (Measure.isProbabilityMeasure_map_iff m.aemeasurable).mpr inferInstance
  obtain ⟨p0, p1⟩ := chance_above hα hβ h
  refine Measure.eq_of_cdf _ _ (StieltjesFunction.ext fun x => ?_)
  rw [dist_given hα hβ h, cdf_eq_real, map_measureReal_apply m measurableSet_Iic]
  have none : (∀ s, 0 < s → x < place γ α β a b s) → expo.real (place γ α β a b ⁻¹' Iic x) = 0 := fun k => by
    rw [measureReal_eq_zero_iff]
    refine measure_mono_null (t := {s | ¬0 < s}) (fun s hs => fun q => ?_) (ae_iff.mp expo_after)
    exact absurd (show place γ α β a b s ≤ x from hs) (not_le.mpr (k s q))
  have same : ∀ x, γ ≤ x → expo.real (place γ α β a b ⁻¹' Iic x) = expo.real {s | 1 - exp (-s) ≤ distGiven γ α β a b x} := fun x hx => by
    refine measureReal_congr ?_
    filter_upwards [expo_after] with s hs
    exact place_le_iff hα hβ h hx hs
  split_ifs with h1 h2
  · exact (none fun s hs => WithBot.coe_lt_coe.mp (h1.trans (place_after hα hβ h hs).2)).symm
  · induction b using WithTop.recTopCoe with
    | top => exact absurd h2 not_top_lt
    | coe b =>
      have b0 := WithTop.coe_lt_coe.mp h.1
      have h2 := WithTop.coe_lt_coe.mp h2
      have e : distGiven γ α β a b b = 1 := div_self p0.ne'
      have q : expo.real (place γ α β a b ⁻¹' Iic b) = 1 := by rw [same b b0.le, e, chance_of_less zero_le_one le_rfl]
      refine le_antisymm ?_ measureReal_le_one
      rw [← q]; exact measureReal_mono (preimage_mono (Iic_subset_Iic.mpr h2.le))
  · have h1 := not_lt.mp h1
    have h2 := not_lt.mp h2
    have f0 : 0 ≤ distGiven γ α β a b x := div_nonneg (by rw [sub_nonneg, exp_le_one_iff]; linarith [hazardAt_le (γ := γ) hα hβ h1]) p0.le
    rcases lt_or_ge x γ with q | q
    · rw [none fun s hs => q.trans (place_after hα hβ h hs).1, distGiven, hazard_before q.le]
      have := hazardAt_le (γ := γ) hα hβ h1
      rw [hazard_before q.le] at this
      rw [le_antisymm this (hazardAt_nonneg hα hβ)]; simp
    · refine ((same x q).trans (chance_of_less f0 ?_)).symm
      refine (div_le_one p0).mpr ?_
      induction b using WithTop.recTopCoe with
      | top => exact sub_le_self _ (exp_pos _).le
      | coe b =>
        have := hazard_mono (γ := γ) hα hβ (WithTop.coe_le_coe.mp h2)
        exact sub_le_sub_left (exp_le_exp.mpr (by linarith)) 1

/-- **The moments by the Exponential.** -/
theorem moment_by_exponential (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) (k : ℕ) : momentGiven γ α β k a b = ∫ s, place γ α β a b s ^ k ∂expo := by
  rw [moment_is_of_law hα hβ h, law_by_exponential hα hβ h, integral_map (place_meas γ α β a b).aemeasurable (by fun_prop)]

/-- All moments of the law given the window are finite. -/
theorem moment_finite (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) (k : ℕ) : Integrable (fun x : ℝ => x ^ k) (lawGiven γ α β a b) := by
  rw [law_by_exponential hα hβ h, integrable_map_measure (by fun_prop) (place_meas γ α β a b).aemeasurable]
  exact place_pow hα hβ h k

end One

end Surpyval.MeasureOffsetMomentsPlace

#print axioms Surpyval.MeasureOffsetMomentsPlace.law_by_exponential
#print axioms Surpyval.MeasureOffsetMomentsPlace.moment_by_exponential
#print axioms Surpyval.MeasureOffsetMomentsPlace.moment_finite
#print axioms Surpyval.MeasureOffsetMomentsPlace.moment_limit
