import SurpyvalProofs.DegradationOffset

/-!
# How fast the angle between the readings and a path turns

Theorem 16 of `degradation_joint.rst`. For a path with one parameter `c` that is not linear the least sum of squares is
`|y|² sin² ϑ(c)`, `ϑ` the angle between the readings and the line along the path; and `ϑ` changes by no more than `Λ` times what
`c` does, with a `Λ` that the times give.
-/

open Filter Topology Set Real InnerProductGeometry

namespace Surpyval.DegradationAngles

open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The angle between `y` and the line along `v`. -/
noncomputable def lineAngle (y v : E) : ℝ := arccos (|⟪y, v⟫| / (‖y‖ * ‖v‖))

lemma lineAngle_eq (y v : E) : lineAngle y v = min (angle y v) (π - angle y v) := by
  have e : |⟪y, v⟫| / (‖y‖ * ‖v‖) = |⟪y, v⟫ / (‖y‖ * ‖v‖)| := by
    rw [abs_div, abs_of_nonneg (mul_nonneg (norm_nonneg y) (norm_nonneg v))]
  unfold lineAngle angle
  rw [e]
  rcases le_total 0 (⟪y, v⟫ / (‖y‖ * ‖v‖)) with h | h
  · rw [abs_of_nonneg h, min_eq_left]
    linarith [arccos_le_pi_div_two.2 h]
  · rw [abs_of_nonpos h, arccos_neg, min_eq_right]
    have : π / 2 ≤ arccos (⟪y, v⟫ / (‖y‖ * ‖v‖)) := by
      have := arccos_le_arccos h; rwa [arccos_zero] at this
    linarith

/-- The angle to a line changes by no more than the line turns. -/
lemma lineAngle_sub_le (y v w : E) : |lineAngle y v - lineAngle y w| ≤ angle v w := by
  have key : |angle y v - angle y w| ≤ angle v w := by
    rw [abs_le]
    have h1 := angle_le_angle_add_angle y v w
    have h2 := angle_le_angle_add_angle y w v
    rw [angle_comm w v] at h2
    constructor <;> linarith
  rw [lineAngle_eq, lineAngle_eq]
  rw [abs_le] at key ⊢
  constructor
  · rcases min_cases (angle y v) (π - angle y v) with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h]
    · linarith [min_le_left (angle y w) (π - angle y w)]
    · linarith [min_le_right (angle y w) (π - angle y w)]
  · rcases min_cases (angle y w) (π - angle y w) with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h]
    · linarith [min_le_left (angle y v) (π - angle y v)]
    · linarith [min_le_right (angle y v) (π - angle y v)]

/-- The sine of the angle is at most the distance from `b` to any point of the line along `a`, over the length of `b`. -/
lemma sin_angle_le {a b : E} (ha : a ≠ 0) (hb : b ≠ 0) (s : ℝ) : sin (angle a b) ≤ ‖b - s • a‖ / ‖b‖ := by
  have na := norm_pos_iff.2 ha
  have nb := norm_pos_iff.2 hb
  rw [le_div_iff₀ nb]
  refine abs_le_of_sq_le_sq' ?_ (norm_nonneg _) |>.2
  have h1 : cos (angle a b) * (‖a‖ * ‖b‖) = ⟪a, b⟫ := cos_angle_mul_norm_mul_norm a b
  have h2 : ‖b - s • a‖ ^ 2 = ‖b‖ ^ 2 - 2 * s * ⟪a, b⟫ + s ^ 2 * ‖a‖ ^ 2 := by
    rw [norm_sub_sq_real, inner_smul_right, norm_smul, mul_pow, norm_eq_abs, sq_abs, real_inner_comm]; ring
  rw [mul_pow, sin_sq, h2, ← h1]
  nlinarith [sq_nonneg (s * ‖a‖ - cos (angle a b) * ‖b‖)]

/-- A curve whose slope is, but for a part along itself, no longer than `L` times its length turns at a rate of `L` at most. -/
lemma turns_slowly {v : ℝ → E} {c : ℝ} {v' : E} {L r : ℝ} (hv : HasDerivAt v v' c) (h0 : v c ≠ 0)
    (hr : ‖v' - r • v c‖ ≤ L * ‖v c‖) {L' : ℝ} (hL : L < L') (hL0 : 0 ≤ L) :
    ∀ᶠ z in 𝓝[>] c, angle (v c) (v z) ≤ L' * (z - c) := by
  have n0 := norm_pos_iff.2 h0
  have hc : Tendsto v (𝓝[>] c) (𝓝 (v c)) := hv.continuousAt.tendsto.mono_left nhdsWithin_le_nhds
  -- the distance to the line, over the step and the length
  have h1 : Tendsto (fun z => ‖v z - (1 + r * (z - c)) • v c‖ / ‖v z‖ / (z - c)) (𝓝[>] c) (𝓝 (‖v' - r • v c‖ / ‖v c‖)) := by
    have h2 := (hasDerivAt_iff_tendsto_slope.1 hv).mono_left (nhdsGT_le_nhdsNE c)
    have h3 := ((h2.sub_const (r • v c)).norm).div hc.norm n0.ne'
    refine h3.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with z hz
    have hz : 0 < z - c := sub_pos.2 hz
    have e : v z - (1 + r * (z - c)) • v c = (z - c) • (slope v c z - r • v c) := by
      rw [smul_sub, slope_def_module, smul_smul, mul_inv_cancel₀ hz.ne', one_smul, smul_smul, add_smul, one_smul, mul_comm r]
      abel
    show ‖slope v c z - r • v c‖ / ‖v z‖ = _
    rw [e, norm_smul, norm_of_nonneg hz.le]
    field_simp
  -- the angle against its sine
  have hle : ‖v' - r • v c‖ / ‖v c‖ < (L + L') / 2 := by
    rw [div_lt_iff₀ n0]
    refine hr.trans_lt (mul_lt_mul_of_pos_right (by linarith) n0)
  have hq : 1 < 2 * L' / (L + L') := by rw [lt_div_iff₀ (by linarith)]; linarith
  have harc : ∀ᶠ t in 𝓝[>] (0 : ℝ), arcsin t ≤ 2 * L' / (L + L') * t := by
    have h2 : HasDerivAt arcsin 1 0 := by simpa using hasDerivAt_arcsin (x := 0) (by norm_num) (by norm_num)
    have h3 := (hasDerivAt_iff_tendsto_slope_zero.1 h2).mono_left (nhdsGT_le_nhdsNE 0)
    filter_upwards [h3.eventually (gt_mem_nhds hq), self_mem_nhdsWithin] with t h4 h5
    have h5 : 0 < t := h5
    simp only [zero_add, arcsin_zero, sub_zero, smul_eq_mul] at h4
    rw [inv_mul_lt_iff₀ h5] at h4
    linarith
  obtain ⟨δ, hδ, hball⟩ := mem_nhdsGT_iff_exists_Ioo_subset.1 harc
  have hδ : 0 < δ := hδ
  have hstep : Tendsto (fun z : ℝ => (L + L') / 2 * (z - c)) (𝓝[>] c) (𝓝 0) := by
    have : Continuous fun z : ℝ => (L + L') / 2 * (z - c) := by fun_prop
    have := (this.tendsto c).mono_left (nhdsWithin_le_nhds (s := Ioi c))
    simpa using this
  have hinner : ∀ᶠ z in 𝓝[>] c, 0 < ⟪v c, v z⟫ := by
    have : Tendsto (fun z => ⟪v c, v z⟫) (𝓝[>] c) (𝓝 ⟪v c, v c⟫) := tendsto_const_nhds.inner hc
    exact this.eventually (lt_mem_nhds (real_inner_self_pos.2 h0))
  filter_upwards [h1.eventually (gt_mem_nhds hle), hstep.eventually (gt_mem_nhds hδ), hinner, self_mem_nhdsWithin,
    hc.eventually (isOpen_ne.mem_nhds h0)] with z h2 h3 h4 hz hz0
  have hz : 0 < z - c := sub_pos.2 hz
  have hs := sin_angle_le h0 hz0 (1 + r * (z - c))
  rw [div_lt_iff₀ hz] at h2
  have hsin : sin (angle (v c) (v z)) ≤ (L + L') / 2 * (z - c) := hs.trans h2.le
  have hright : angle (v c) (v z) ≤ π / 2 := by
    unfold angle
    exact arccos_le_pi_div_two.2 (div_nonneg h4.le (mul_nonneg (norm_nonneg _) (norm_nonneg _)))
  have hpos : 0 < (L + L') / 2 * (z - c) := mul_pos (by linarith) hz
  calc angle (v c) (v z) = arcsin (sin (angle (v c) (v z))) :=
        (arcsin_sin (by linarith [angle_nonneg (v c) (v z), pi_pos]) hright).symm
    _ ≤ arcsin ((L + L') / 2 * (z - c)) := monotone_arcsin hsin
    _ ≤ 2 * L' / (L + L') * ((L + L') / 2 * (z - c)) := hball ⟨hpos, h3⟩
    _ = L' * (z - c) := by have : L + L' ≠ 0 := by linarith
                           field_simp

/-- **Theorem 16, the general step** of degradation_joint.rst. If at each `c` of a stretch the slope of the path is, but for a part
along the path, no longer than `L` times the path, the angle changes by at most `L` times what `c` does. -/
theorem angle_lipschitz {v v' : ℝ → E} {I : Set ℝ} (hI : I.OrdConnected) {L : ℝ} (hL : 0 ≤ L)
    (hv : ∀ c ∈ I, HasDerivAt v (v' c) c) (h0 : ∀ c ∈ I, v c ≠ 0) (hr : ∀ c ∈ I, ∃ r : ℝ, ‖v' c - r • v c‖ ≤ L * ‖v c‖)
    (y : E) {c c' : ℝ} (hc : c ∈ I) (hc' : c' ∈ I) : |lineAngle y (v c) - lineAngle y (v c')| ≤ L * |c - c'| := by
  -- the angle between two places of the curve
  have between : ∀ a ∈ I, ∀ b ∈ I, a ≤ b → angle (v a) (v b) ≤ L * (b - a) := by
    intro a ha b hb hab
    have hsub : Icc a b ⊆ I := hI.out ha hb
    have each : ∀ L' > L, angle (v a) (v b) ≤ L' * (b - a) := by
      intro L' hL'
      have hcont : ContinuousOn (fun z => angle (v a) (v z)) (Icc a b) := fun z hz => by
        have h1 : ContinuousAt (fun z => (v a, v z)) z := continuousAt_const.prodMk (hv z (hsub hz)).continuousAt
        exact (ContinuousAt.comp (g := fun p : E × E => angle p.1 p.2) (continuousAt_angle (h0 a ha) (h0 z (hsub hz))) h1).continuousWithinAt
      have := image_le_of_liminf_slope_right_lt_deriv_boundary (f := fun z => angle (v a) (v z)) (f' := fun _ => (L + L') / 2)
        (B := fun z => L' * (z - a)) (B' := fun _ => L') hcont (fun z hz r hr' => by
          obtain ⟨s, hs⟩ := hr z (hsub ⟨hz.1, hz.2.le⟩)
          have h2 := turns_slowly (hv z (hsub ⟨hz.1, hz.2.le⟩)) (h0 z (hsub ⟨hz.1, hz.2.le⟩)) hs
            (show L < (L + L') / 2 by linarith) hL
          refine Eventually.frequently ?_
          filter_upwards [h2, self_mem_nhdsWithin] with w h3 hw
          have hw : 0 < w - z := sub_pos.2 hw
          rw [slope_def_field, div_lt_iff₀ hw]
          have := angle_le_angle_add_angle (v a) (v z) (v w)
          have := mul_lt_mul_of_pos_right hr' hw
          linarith) (by simp [angle_self (h0 a ha)]) (fun z => by
          simpa using ((hasDerivAt_id' z).sub_const a).const_mul L') (fun z _ _ => by linarith) (right_mem_Icc.2 hab)
      exact this
    refine le_of_forall_pos_le_add fun ε hε => ?_
    have h2 := each (L + ε / (b - a + 1)) (by have : 0 < b - a + 1 := by linarith
                                              have := div_pos hε this; linarith)
    refine h2.trans ?_
    have h3 : ε / (b - a + 1) * (b - a) ≤ ε := by
      rw [div_mul_eq_mul_div, div_le_iff₀ (by linarith)]
      nlinarith
    linarith
  refine (lineAngle_sub_le y _ _).trans ?_
  rcases le_total c c' with h | h
  · rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.2 h)]; exact between c hc c' hc' h
  · rw [abs_of_nonneg (sub_nonneg.2 h), angle_comm]; exact between c' hc' c hc h

/-- **The least sum of squares** (before Theorem 14 of degradation_joint.rst): the best multiple of `v` leaves
`|y|² sin² ϑ`. -/
theorem least_squares_angle (y : E) {v : E} (hv : v ≠ 0) :
    (∀ a : ℝ, ‖y‖ ^ 2 * sin (lineAngle y v) ^ 2 ≤ ‖y - a • v‖ ^ 2) ∧ ∃ a : ℝ, ‖y - a • v‖ ^ 2 = ‖y‖ ^ 2 * sin (lineAngle y v) ^ 2 := by
  have nv := norm_pos_iff.2 hv
  have hsin : ‖y‖ ^ 2 * sin (lineAngle y v) ^ 2 = ‖y‖ ^ 2 - ⟪y, v⟫ ^ 2 / ‖v‖ ^ 2 := by
    have h1 : cos (lineAngle y v) = |⟪y, v⟫| / (‖y‖ * ‖v‖) := by
      unfold lineAngle
      refine cos_arccos (by have : 0 ≤ |⟪y, v⟫| / (‖y‖ * ‖v‖) := by positivity
                            linarith) ?_
      rcases eq_or_ne y 0 with rfl | hy
      · simp
      · rw [div_le_one (mul_pos (norm_pos_iff.2 hy) nv)]; exact abs_real_inner_le_norm y v
    rw [sin_sq, h1, div_pow, sq_abs]
    rcases eq_or_ne y 0 with rfl | hy
    · simp
    · have := norm_pos_iff.2 hy; field_simp
  have form : ∀ a : ℝ, ‖y - a • v‖ ^ 2 = ‖y‖ ^ 2 - ⟪y, v⟫ ^ 2 / ‖v‖ ^ 2 + (a * ‖v‖ - ⟪y, v⟫ / ‖v‖) ^ 2 := by
    intro a
    rw [norm_sub_sq_real, inner_smul_right, norm_smul, mul_pow, norm_eq_abs, sq_abs]
    field_simp; ring
  rw [hsin]
  refine ⟨fun a => by rw [form]; linarith [sq_nonneg (a * ‖v‖ - ⟪y, v⟫ / ‖v‖)], ⟪y, v⟫ / ‖v‖ ^ 2, ?_⟩
  rw [form]
  have : ⟪y, v⟫ / ‖v‖ ^ 2 * ‖v‖ - ⟪y, v⟫ / ‖v‖ = 0 := by field_simp; ring
  rw [this]; ring

end Surpyval.DegradationAngles

#print axioms Surpyval.DegradationAngles.angle_lipschitz
#print axioms Surpyval.DegradationAngles.least_squares_angle
