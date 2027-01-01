import SurpyvalProofs.MeasureOffsetMomentsWindow

/-!
# Mean, variance and skewness, and how two rising functions of one Exponential compare

For Theorem 4 of `docs/proofs/moments_offset_windows.rst`. `meanOf`, `varOf` and `skewOf` are the mean, the variance and the skewness of a law on the real line. `mom R k` is the `k`th moment of
`R S` for an Exponential `S` of the mean 1.

* `mean_of_map`, `var_of_map`, `skew_of_map`: those of the law of `R S` by its first three moments.
* `square_below`: of two rising functions with the same mean, whose difference is never first below 0 and later above, the first has the lower mean square. `cube_below`: of two with the same mean and
  the same mean square, whose difference is never above, then below and then above 0 again, the first has the lower mean cube. Both are Theorem 1 with the distribution functions read off the
  functions.
* `slopes_from_left`, `slopes_plain`: how often the difference of two such functions takes turns, by the slope of the log of the ratio of their slopes.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.MeasureOffsetMomentsSkew

open MeasureOffsetMomentsTurns MeasureOffsetMomentsPlace MeasureOffsetMomentsWindow

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## The three numbers of a law -/

/-- The mean of a law. -/
noncomputable def meanOf (μ : Measure ℝ) : ℝ := ∫ x, x ∂μ

/-- Its variance. -/
noncomputable def varOf (μ : Measure ℝ) : ℝ := ∫ x, (x - meanOf μ) ^ 2 ∂μ

/-- Its skewness: the mean of the cubes of the distances to the mean, over the cube of the standard deviation. -/
noncomputable def skewOf (μ : Measure ℝ) : ℝ := (∫ x, (x - meanOf μ) ^ 3 ∂μ) / √(varOf μ) ^ 3

section Three

variable {μ : Measure ℝ} [IsProbabilityMeasure μ]

/-- An integral term by term. -/
lemma four_terms {f g h : ℝ → ℝ} (hf : Integrable f μ) (hg : Integrable g μ) (hh : Integrable h μ) (a b c d : ℝ) :
    ∫ x, (a + b * f x + c * g x + d * h x) ∂μ = a + b * ∫ x, f x ∂μ + c * ∫ x, g x ∂μ + d * ∫ x, h x ∂μ := by
  have j0 : Integrable (fun _ : ℝ => a) μ := integrable_const a
  have j1 : Integrable (fun x => a + b * f x) μ := j0.add (hf.const_mul b)
  have j2 : Integrable (fun x => a + b * f x + c * g x) μ := j1.add (hg.const_mul c)
  rw [integral_add j2 (hh.const_mul d), integral_add j1 (hg.const_mul c), integral_add j0 (hf.const_mul b), integral_const_mul, integral_const_mul, integral_const_mul, integral_const]
  simp

lemma var_by_moments (h : Integrable (fun x : ℝ => x ^ 2) μ) : varOf μ = ∫ x, x ^ 2 ∂μ - meanOf μ ^ 2 := by
  have i1 : Integrable (fun x : ℝ => x) μ := by simpa using lower_moment (show 1 ≤ 2 by norm_num) h
  have e : ∀ x : ℝ, (x - meanOf μ) ^ 2 = meanOf μ ^ 2 + -(2 * meanOf μ) * x + 1 * x ^ 2 + 0 * x := fun x => by ring
  rw [varOf, integral_congr_ae (Eventually.of_forall e), four_terms i1 h i1, show ∫ x, x ∂μ = meanOf μ from rfl]; ring

lemma third_by_moments (h : Integrable (fun x : ℝ => x ^ 3) μ) :
    ∫ x, (x - meanOf μ) ^ 3 ∂μ = ∫ x, x ^ 3 ∂μ - 3 * meanOf μ * ∫ x, x ^ 2 ∂μ + 2 * meanOf μ ^ 3 := by
  have i1 : Integrable (fun x : ℝ => x) μ := by simpa using lower_moment (show 1 ≤ 3 by norm_num) h
  have i2 := lower_moment (show 2 ≤ 3 by norm_num) h
  have e : ∀ x : ℝ, (x - meanOf μ) ^ 3 = -meanOf μ ^ 3 + 3 * meanOf μ ^ 2 * x + -(3 * meanOf μ) * x ^ 2 + 1 * x ^ 3 := fun x => by ring
  rw [integral_congr_ae (Eventually.of_forall e), four_terms i1 i2 h, show ∫ x, x ∂μ = meanOf μ from rfl]; ring

end Three

/-! ## Functions of the Exponential -/

/-- The `k`th moment of `R S`. -/
noncomputable def mom (R : ℝ → ℝ) (k : ℕ) : ℝ := ∫ s, R s ^ k ∂expo

/-- The skewness by the three moments. -/
noncomputable def skewBy (m₁ m₂ m₃ : ℝ) : ℝ := (m₃ - 3 * m₁ * m₂ + 2 * m₁ ^ 3) / √(m₂ - m₁ ^ 2) ^ 3

section Maps

variable {R : ℝ → ℝ}

lemma map_probability (hm : Measurable R) : IsProbabilityMeasure (expo.map R) := (Measure.isProbabilityMeasure_map_iff hm.aemeasurable).mpr inferInstance

lemma map_moment (hm : Measurable R) (k : ℕ) : ∫ x, x ^ k ∂expo.map R = mom R k := integral_map hm.aemeasurable (by fun_prop)

lemma map_finite (hm : Measurable R) {k : ℕ} : Integrable (fun x : ℝ => x ^ k) (expo.map R) ↔ Integrable (fun s => R s ^ k) expo :=
  integrable_map_measure (by fun_prop) hm.aemeasurable

lemma mean_of_map (hm : Measurable R) : meanOf (expo.map R) = mom R 1 := by rw [← map_moment hm, meanOf]; simp

lemma var_of_map (hm : Measurable R) (hi : Integrable (fun s => R s ^ 2) expo) : varOf (expo.map R) = mom R 2 - mom R 1 ^ 2 := by
  have := map_probability hm
  rw [var_by_moments ((map_finite hm).mpr hi), map_moment hm, mean_of_map hm]

lemma skew_of_map (hm : Measurable R) (hi : Integrable (fun s => R s ^ 3) expo) : skewOf (expo.map R) = skewBy (mom R 1) (mom R 2) (mom R 3) := by
  have := map_probability hm
  have i3 := (map_finite hm).mpr hi
  rw [skewOf, third_by_moments i3, var_of_map hm ((map_finite hm).mp (lower_moment (by norm_num) i3)), map_moment hm, map_moment hm, mean_of_map hm, skewBy]

lemma pow_lower (hm : Measurable R) {j k : ℕ} (hjk : j ≤ k) (hi : Integrable (fun s => R s ^ k) expo) : Integrable (fun s => R s ^ j) expo := by
  have := map_probability hm
  exact (map_finite hm).mp (lower_moment hjk ((map_finite hm).mpr hi))

/-- The moments of `c + d R S`. -/
lemma mom_line (hm : Measurable R) (c d : ℝ) (hi : Integrable (fun s => R s ^ 3) expo) :
    mom (fun s => c + d * R s) 1 = c + d * mom R 1 ∧ mom (fun s => c + d * R s) 2 = c ^ 2 + 2 * c * d * mom R 1 + d ^ 2 * mom R 2 ∧
      mom (fun s => c + d * R s) 3 = c ^ 3 + 3 * c ^ 2 * d * mom R 1 + 3 * c * d ^ 2 * mom R 2 + d ^ 3 * mom R 3 := by
  have i1 := pow_lower hm (show 1 ≤ 3 by norm_num) hi
  have i2 := pow_lower hm (show 2 ≤ 3 by norm_num) hi
  unfold mom
  refine ⟨?_, ?_, ?_⟩
  · have e : ∀ s, (c + d * R s) ^ 1 = c + d * R s ^ 1 + 0 * R s ^ 2 + 0 * R s ^ 3 := fun s => by ring
    rw [integral_congr_ae (Eventually.of_forall e), four_terms i1 i2 hi]; ring
  · have e : ∀ s, (c + d * R s) ^ 2 = c ^ 2 + 2 * c * d * R s ^ 1 + d ^ 2 * R s ^ 2 + 0 * R s ^ 3 := fun s => by ring
    rw [integral_congr_ae (Eventually.of_forall e), four_terms i1 i2 hi]; ring
  · have e : ∀ s, (c + d * R s) ^ 3 = c ^ 3 + 3 * c ^ 2 * d * R s ^ 1 + 3 * c * d ^ 2 * R s ^ 2 + d ^ 3 * R s ^ 3 := fun s => by ring
    rw [integral_congr_ae (Eventually.of_forall e), four_terms i1 i2 hi]

/-- A factor above 0 and a move: the variance and the skewness. -/
lemma line_three (c : ℝ) {d m₁ m₂ m₃ : ℝ} (hd : 0 < d) (hv : 0 < m₂ - m₁ ^ 2) :
    (c ^ 2 + 2 * c * d * m₁ + d ^ 2 * m₂) - (c + d * m₁) ^ 2 = d ^ 2 * (m₂ - m₁ ^ 2) ∧
      skewBy (c + d * m₁) (c ^ 2 + 2 * c * d * m₁ + d ^ 2 * m₂) (c ^ 3 + 3 * c ^ 2 * d * m₁ + 3 * c * d ^ 2 * m₂ + d ^ 3 * m₃) = skewBy m₁ m₂ m₃ := by
  have e : (c ^ 2 + 2 * c * d * m₁ + d ^ 2 * m₂) - (c + d * m₁) ^ 2 = d ^ 2 * (m₂ - m₁ ^ 2) := by ring
  refine ⟨e, ?_⟩
  rw [skewBy, skewBy, e, sqrt_mul (by positivity), sqrt_sq hd.le, mul_pow]
  have : 0 < √(m₂ - m₁ ^ 2) := sqrt_pos.mpr hv
  field_simp
  ring

end Maps

/-! ## Two rising functions -/

/-- A function of the hazard that is continuous and strictly rises after 0. -/
structure Rising (Q : ℝ → ℝ) : Prop where
  meas : Measurable Q
  cont : ContinuousOn Q (Ioi 0)
  mono : StrictMonoOn Q (Ioi 0)

section Two

variable {Q₁ Q₂ : ℝ → ℝ}

/-- If the laws are the same, so are the functions. -/
lemma same_law_same_place (h₁ : Rising Q₁) (h₂ : Rising Q₂) (e : cdf (expo.map Q₁) = cdf (expo.map Q₂)) : ∀ s, 0 < s → Q₁ s = Q₂ s := by
  have no : ∀ {P R : ℝ → ℝ}, Rising P → Rising R → cdf (expo.map P) = cdf (expo.map R) → ∀ s, 0 < s → ¬P s < R s := by
    intro P R hP hR e s hs hlt
    have iP := map_probability hP.meas
    have iR := map_probability hR.meas
    have c : ContinuousAt P s := hP.cont.continuousAt (Ioi_mem_nhds hs)
    obtain ⟨s', h1, h2⟩ := ((c.tendsto.mono_left nhdsWithin_le_nhds).eventually (gt_mem_nhds hlt) |>.and (self_mem_nhdsWithin : Ioi s ∈ 𝓝[>] s)).exists
    have h2 : s < s' := h2
    have hs' : 0 < s' := hs.trans h2
    have k := congrArg (fun F => F (P s')) e
    simp only [cdf_eq_real, map_measureReal_apply hP.meas measurableSet_Iic, map_measureReal_apply hR.meas measurableSet_Iic] at k
    have a : 1 - exp (-s') ≤ expo.real (P ⁻¹' Iic (P s')) := by
      rw [← expo_upto hs'.le, Measure.real, Measure.real]
      refine ENNReal.toReal_mono (measure_ne_top _ _) (measure_mono_ae ?_)
      filter_upwards [expo_after] with u hu hu'
      exact hP.mono.monotoneOn hu hs' hu'
    have b : expo.real (R ⁻¹' Iic (P s')) ≤ 1 - exp (-s) := by
      rw [← expo_upto hs.le, Measure.real, Measure.real]
      refine ENNReal.toReal_mono (measure_ne_top _ _) (measure_mono_ae ?_)
      filter_upwards [expo_after] with u hu hu'
      exact ((hR.mono.lt_iff_lt hu hs).mp (lt_of_le_of_lt hu' h1)).le
    have := exp_lt_exp.mpr (neg_lt_neg h2)
    linarith
  exact fun s hs => le_antisymm (not_lt.mp (no h₂ h₁ e.symm s hs)) (not_lt.mp (no h₁ h₂ e s hs))

lemma gap_swap (μ ν : Measure ℝ) {σ : ℝ} {k : ℕ} {S : Set ℝ} (h : TurnsFrom (-σ) k (distGap μ ν) S) : TurnsFrom σ k (distGap ν μ) S := by
  obtain ⟨z, hz, h⟩ := h
  refine ⟨z, hz, fun i hi => ⟨(h i hi).1, ?_⟩⟩
  have := (h i hi).2
  unfold distGap at this ⊢; linarith

lemma turns_swap {σ : ℝ} {k : ℕ} {S : Set ℝ} (h : TurnsFrom σ k (fun s => Q₂ s - Q₁ s) S) : TurnsFrom (-σ) k (fun s => Q₁ s - Q₂ s) S := by
  obtain ⟨z, hz, h⟩ := h
  exact ⟨z, hz, fun i hi => ⟨(h i hi).1, by have := (h i hi).2; linarith⟩⟩

/-- **Theorem 1, 1 by the functions**: with the same mean, and a difference that is never below 0 and later above, the first has the lower mean square. -/
theorem square_below (h₁ : Rising Q₁) (h₂ : Rising Q₂) (i₁ : Integrable (fun s => Q₁ s ^ 2) expo) (i₂ : Integrable (fun s => Q₂ s ^ 2) expo) (e : mom Q₁ 1 = mom Q₂ 1)
    (hne : ∃ s, 0 < s ∧ Q₁ s ≠ Q₂ s) (hn : ¬TurnsFrom (-1) 2 (fun s => Q₁ s - Q₂ s) (Ioi 0)) : mom Q₁ 2 < mom Q₂ 2 := by
  have p1 := map_probability h₁.meas
  have p2 := map_probability h₂.meas
  have j1 := (map_finite h₁.meas).mpr i₁
  have j2 := (map_finite h₂.meas).mpr i₂
  have z : ∀ x, expo.map Q₁ {x} = 0 := fun x => atom h₁ x
  have z' : ∀ x, expo.map Q₂ {x} = 0 := fun x => atom h₂ x
  have c1 := MeasureOffsetMomentsLaw.cdf_of_no_atoms _ z
  have c2 := MeasureOffsetMomentsLaw.cdf_of_no_atoms _ z'
  have he : ∀ k ≤ 1, ∫ x, x ^ k ∂expo.map Q₂ = ∫ x, x ^ k ∂expo.map Q₁ := fun k hk => by
    interval_cases k
    · simp
    · rw [map_moment h₁.meas, map_moment h₂.meas, e]
  have d : cdf (expo.map Q₂) ≠ cdf (expo.map Q₁) := fun q => by
    obtain ⟨s, hs, hs'⟩ := hne
    exact hs' (same_law_same_place h₁ h₂ q.symm s hs)
  have back : ∀ σ k, TurnsFrom σ k (distGap (expo.map Q₂) (expo.map Q₁)) univ → TurnsFrom σ k (fun s => Q₁ s - Q₂ s) (Ioi 0) := fun σ k q => by
    have := turns_swap (places_turn h₂.meas h₁.meas h₂.mono h₁.mono q); rwa [neg_neg] at this
  have t := takesTurns_iff.mp (same_moments_turns (m := 1) c2 c1 d (by simpa using lower_moment (show 1 ≤ 2 by norm_num) j2) (by simpa using lower_moment (show 1 ≤ 2 by norm_num) j1) he)
  have t1 : TurnsFrom 1 2 (distGap (expo.map Q₂) (expo.map Q₁)) univ := t.resolve_right fun q => hn (back _ _ q)
  have t2 : ¬TakesTurns 3 (distGap (expo.map Q₂) (expo.map Q₁)) univ := fun q => by
    rcases takesTurns_iff.mp q with q | q
    · exact hn (back _ _ q).drop
    · exact hn ((back _ _ q).take (by norm_num))
  have := next_moment (m := 1) c2 c1 j2 j1 he t2 t1
  rw [map_moment h₁.meas, map_moment h₂.meas] at this
  norm_num at this; exact this
where
  atom {Q : ℝ → ℝ} (h : Rising Q) (x : ℝ) : expo.map Q {x} = 0 := by
    rw [Measure.map_apply h.meas (measurableSet_singleton x)]
    have sub : Q ⁻¹' {x} ⊆ {s | ¬0 < s} ∪ (Q ⁻¹' {x} ∩ Ioi 0) := fun s hs => by
      by_cases q : 0 < s
      · exact Or.inr ⟨hs, q⟩
      · exact Or.inl q
    refine measure_mono_null sub (measure_union_null (ae_iff.mp expo_after) ?_)
    have one : (Q ⁻¹' {x} ∩ Ioi 0).Subsingleton := fun s hs s' hs' => h.mono.injOn hs.2 hs'.2 (hs.1.trans hs'.1.symm)
    have ac : expo ≪ volume := by rw [expo_density]; exact withDensity_absolutelyContinuous _ _
    exact ac (one.measure_zero volume)

/-- **Theorem 1, 2 by the functions**: with the same mean and the same mean square, and a difference that is never above 0, later below and then above again, the first has the lower mean cube. -/
theorem cube_below (h₁ : Rising Q₁) (h₂ : Rising Q₂) (i₁ : Integrable (fun s => Q₁ s ^ 3) expo) (i₂ : Integrable (fun s => Q₂ s ^ 3) expo) (e1 : mom Q₁ 1 = mom Q₂ 1)
    (e2 : mom Q₁ 2 = mom Q₂ 2) (hne : ∃ s, 0 < s ∧ Q₁ s ≠ Q₂ s) (hn : ¬TurnsFrom 1 3 (fun s => Q₁ s - Q₂ s) (Ioi 0)) : mom Q₁ 3 < mom Q₂ 3 := by
  have p1 := map_probability h₁.meas
  have p2 := map_probability h₂.meas
  have j1 := (map_finite h₁.meas).mpr i₁
  have j2 := (map_finite h₂.meas).mpr i₂
  have c1 := MeasureOffsetMomentsLaw.cdf_of_no_atoms _ fun x => square_below.atom h₁ x
  have c2 := MeasureOffsetMomentsLaw.cdf_of_no_atoms _ fun x => square_below.atom h₂ x
  have he : ∀ k ≤ 2, ∫ x, x ^ k ∂expo.map Q₁ = ∫ x, x ^ k ∂expo.map Q₂ := fun k hk => by
    interval_cases k
    · simp
    · rw [map_moment h₁.meas, map_moment h₂.meas, e1]
    · rw [map_moment h₁.meas, map_moment h₂.meas, e2]
  have d : cdf (expo.map Q₁) ≠ cdf (expo.map Q₂) := fun q => by
    obtain ⟨s, hs, hs'⟩ := hne
    exact hs' (same_law_same_place h₁ h₂ q s hs)
  have go : ∀ σ k, TurnsFrom σ k (distGap (expo.map Q₁) (expo.map Q₂)) univ → TurnsFrom (-σ) k (fun s => Q₁ s - Q₂ s) (Ioi 0) := fun σ k q =>
    places_turn h₁.meas h₂.meas h₁.mono h₂.mono q
  have t := takesTurns_iff.mp (same_moments_turns (m := 2) c1 c2 d (lower_moment (by norm_num) j1) (lower_moment (by norm_num) j2) he)
  have t1 : TurnsFrom 1 3 (distGap (expo.map Q₁) (expo.map Q₂)) univ := t.resolve_right fun q => hn (by simpa using go _ _ q)
  have t2 : ¬TakesTurns 4 (distGap (expo.map Q₁) (expo.map Q₂)) univ := fun q => by
    rcases takesTurns_iff.mp q with q | q
    · exact hn (by simpa using (go _ _ q).drop)
    · exact hn (by simpa using (go _ _ q).take (show 3 ≤ 4 by norm_num))
  have := next_moment (m := 2) c1 c2 j1 j2 he t2 t1
  rw [map_moment h₁.meas, map_moment h₂.meas] at this
  norm_num at this; linarith

/-! ## By the slopes -/

variable {q₁ q₂ κ : ℝ → ℝ}

/-- What is asked of the slopes `q₁` and `q₂` of the two functions: they are above 0, and the log of their ratio has the slope `κ`. -/
structure Slopes (Q₁ Q₂ q₁ q₂ κ : ℝ → ℝ) : Prop where
  d1 : ∀ s, 0 < s → HasDerivAt Q₁ (q₁ s) s
  d2 : ∀ s, 0 < s → HasDerivAt Q₂ (q₂ s) s
  p1 : ∀ s, 0 < s → 0 < q₁ s
  p2 : ∀ s, 0 < s → 0 < q₂ s
  ratio : ∀ s, 0 < s → HasDerivAt (fun s => log (q₁ s) - log (q₂ s)) (κ s) s

lemma Slopes.to_log (H : Slopes Q₁ Q₂ q₁ q₂ κ) {σ : ℝ} {k : ℕ} (h : TurnsFrom σ (k + 1) (fun s => q₁ s - q₂ s) (Ioi 0)) : TurnsFrom (-σ) k κ (Ioi 0) :=
  slope_turns (I := Ioi 0) ordConnected_Ioi (fun s hs => H.ratio s hs) (h.congr_sign fun s hs τ q => log_sign (H.p1 s hs) (H.p2 s hs) τ q)

/-- If the difference takes turns at `k + 2` points, `κ` does at `k`, from the same sign. -/
theorem slopes_plain (H : Slopes Q₁ Q₂ q₁ q₂ κ) {σ : ℝ} {k : ℕ} (h : TurnsFrom σ (k + 2) (fun s => Q₁ s - Q₂ s) (Ioi 0)) : TurnsFrom σ k κ (Ioi 0) := by
  have := H.to_log (slope_turns (I := Ioi 0) ordConnected_Ioi (fun s hs => (H.d1 s hs).sub (H.d2 s hs)) h)
  rwa [neg_neg] at this

/-- If the difference goes to 0 at 0 and takes turns at `k + 1` points, `κ` does at `k`, from the other sign. -/
theorem slopes_from_left (H : Slopes Q₁ Q₂ q₁ q₂ κ) (h0 : Tendsto (fun s => Q₁ s - Q₂ s) (𝓝[>] 0) (𝓝 0)) {σ : ℝ} {k : ℕ}
    (h : TurnsFrom σ (k + 1) (fun s => Q₁ s - Q₂ s) (Ioi 0)) : TurnsFrom (-σ) k κ (Ioi 0) :=
  H.to_log (slope_turns_left (I := Ioi 0) ordConnected_Ioi (fun s hs => (H.d1 s hs).sub (H.d2 s hs)) (fun z hz => by
    filter_upwards [Ioo_mem_nhdsGT (show (0 : ℝ) < z from hz)] with x hx using ⟨hx.1, hx.2⟩) h0 h)

end Two

/-! ## A variance above 0 -/

/-- A rising function has a variance above 0. -/
lemma rising_var {Q : ℝ → ℝ} (h : Rising Q) (hi : Integrable (fun s => Q s ^ 2) expo) : 0 < mom Q 2 - mom Q 1 ^ 2 := by
  rw [← var_of_map h.meas hi, varOf, integral_map h.meas.aemeasurable (by fun_prop)]
  set m := meanOf (expo.map Q)
  have i1 : Integrable (fun s => Q s) expo := by simpa using pow_lower h.meas (show 1 ≤ 2 by norm_num) hi
  have i : Integrable (fun s => (Q s - m) ^ 2) expo := by
    have e : ∀ s, (Q s - m) ^ 2 = Q s ^ 2 - 2 * m * Q s + m ^ 2 := fun s => by ring
    simp only [e]; exact (hi.sub (i1.const_mul _)).add (integrable_const _)
  refine lt_of_le_of_ne (integral_nonneg fun s => sq_nonneg _) fun e => ?_
  have z := (integral_eq_zero_iff_of_nonneg (fun s => sq_nonneg _) i).mp e.symm
  have n := square_below.atom h m
  rw [Measure.map_apply h.meas (measurableSet_singleton m)] at n
  have : ∀ᵐ s ∂expo, s ∈ Q ⁻¹' {m} := by
    filter_upwards [z] with s hs
    simp only [Pi.zero_apply] at hs
    exact sub_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp hs)
  have u := prob_compl_eq_zero_iff (μ := expo) (h.meas (measurableSet_singleton m)) |>.mp (ae_iff.mp this)
  rw [n] at u; exact zero_ne_one u

end Surpyval.MeasureOffsetMomentsSkew

#print axioms Surpyval.MeasureOffsetMomentsSkew.square_below
#print axioms Surpyval.MeasureOffsetMomentsSkew.cube_below
#print axioms Surpyval.MeasureOffsetMomentsSkew.slopes_plain
#print axioms Surpyval.MeasureOffsetMomentsSkew.slopes_from_left
