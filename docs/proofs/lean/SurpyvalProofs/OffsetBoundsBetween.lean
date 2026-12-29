import SurpyvalProofs.OffsetsMixturesHeld

/-!
# A unit that failed between two times

Lemma 3 of `docs/proofs/offset_bounds.rst` and what follows it: the slopes of `log P`, `P = F₀ (z + D) - F₀ z`, along a way, the coordinates of a distance, and the forms
in which `log P` is worked out. `u` is minus the second slope of the log density.
-/

open Set Filter Topology Real MeasureTheory

namespace Surpyval.OffsetBoundsBetween

variable (L : FirstPageLaw.Law)

/-- The chance to fail between `z` and `z + D`. -/
noncomputable def pP (z D : ℝ) : ℝ := L.F (z + D) - L.F z
noncomputable def p1 (z D : ℝ) : ℝ := L.φ z / pP L z D
noncomputable def p2 (z D : ℝ) : ℝ := L.φ (z + D) / pP L z D
noncomputable def ee (z D : ℝ) : ℝ := p2 L z D - p1 L z D
noncomputable def kzz (z D : ℝ) : ℝ := ee L z D * (ee L z D - L.h' (z + D)) + p1 L z D * (L.h' z - L.h' (z + D))
noncomputable def kzD (z D : ℝ) : ℝ := p2 L z D * (ee L z D - L.h' (z + D))
noncomputable def kDD (z D : ℝ) : ℝ := p2 L z D * (p2 L z D - L.h' (z + D))

/-- The mean under the density `f₀ / P` on `(z, z + D)`. -/
noncomputable def mean (z D : ℝ) (g : ℝ → ℝ) : ℝ := (∫ y in z..(z + D), L.φ y * g y) / pP L z D

variable {L} {z D : ℝ}

lemma pP_pos (hD : 0 < D) : 0 < pP L z D := sub_pos.mpr (L.F_mono (by linarith))
lemma p1_pos (hD : 0 < D) : 0 < p1 L z D := div_pos (L.φ_pos _) (pP_pos hD)
lemma p2_pos (hD : 0 < D) : 0 < p2 L z D := div_pos (L.φ_pos _) (pP_pos hD)

lemma ee_is : ee L z D = (L.φ (z + D) - L.φ z) / pP L z D := by unfold ee p1 p2; ring

/-- **Lemma 3 (c)**, first part: `s₂ ≤ e ≤ s₁`, and strictly. -/
lemma ee_between (hD : 0 < D) : L.h' (z + D) < ee L z D ∧ ee L z D < L.h' z := by
  have hP := pP_pos (L := L) (z := z) hD
  obtain ⟨a, b⟩ := L.rise (show z < z + D by linarith)
  rw [ee_is]
  exact ⟨by rw [lt_div_iff₀ hP]; exact a, by rw [div_lt_iff₀ hP]; exact b⟩

/-- `p₂` is above `s₂`. -/
lemma p2_above (hD : 0 < D) : L.h' (z + D) < p2 L z D := by
  have := (ee_between (L := L) (z := z) hD).1
  have := p1_pos (L := L) (z := z) hD
  unfold ee at *; linarith

/-- The slopes along a way `z = Z τ`, `D = Δ τ`, with the first derivatives `z₁` and `D₁`: those of `log P`, `e`, `p₂` and `p₁`. -/
theorem slopes_on_way {Z Δ : ℝ → ℝ} {z₁ D₁ τ : ℝ} (hz : HasDerivAt Z z₁ τ) (hd : HasDerivAt Δ D₁ τ) (hD : 0 < Δ τ) :
    HasDerivAt (fun τ => log (pP L (Z τ) (Δ τ))) (ee L (Z τ) (Δ τ) * z₁ + p2 L (Z τ) (Δ τ) * D₁) τ ∧
    HasDerivAt (fun τ => ee L (Z τ) (Δ τ)) (-(kzz L (Z τ) (Δ τ) * z₁ + kzD L (Z τ) (Δ τ) * D₁)) τ ∧
    HasDerivAt (fun τ => p2 L (Z τ) (Δ τ)) (-(kzD L (Z τ) (Δ τ) * z₁ + kDD L (Z τ) (Δ τ) * D₁)) τ ∧
    HasDerivAt (fun τ => p1 L (Z τ) (Δ τ)) (p1 L (Z τ) (Δ τ) * (L.h' (Z τ) - ee L (Z τ) (Δ τ)) * z₁ - p1 L (Z τ) (Δ τ) * p2 L (Z τ) (Δ τ) * D₁) τ := by
  have hP := (pP_pos (L := L) (z := Z τ) hD).ne'
  have hs : HasDerivAt (fun τ => Z τ + Δ τ) (z₁ + D₁) τ := hz.add hd
  have dP : HasDerivAt (fun τ => pP L (Z τ) (Δ τ)) (L.φ (Z τ + Δ τ) * (z₁ + D₁) - L.φ (Z τ) * z₁) τ :=
    ((L.hasDeriv_F _).comp τ hs).sub ((L.hasDeriv_F _).comp τ hz)
  have d2 : HasDerivAt (fun τ => p2 L (Z τ) (Δ τ)) (-(kzD L (Z τ) (Δ τ) * z₁ + kDD L (Z τ) (Δ τ) * D₁)) τ := by
    refine (((L.hasDeriv_φ _).comp τ hs).div dP hP).congr_deriv ?_
    simp only [Function.comp, kzD, kDD, ee, p1, p2]; field_simp; ring
  have d1 : HasDerivAt (fun τ => p1 L (Z τ) (Δ τ)) (p1 L (Z τ) (Δ τ) * (L.h' (Z τ) - ee L (Z τ) (Δ τ)) * z₁ - p1 L (Z τ) (Δ τ) * p2 L (Z τ) (Δ τ) * D₁) τ := by
    refine (((L.hasDeriv_φ _).comp τ hz).div dP hP).congr_deriv ?_
    simp only [Function.comp, ee, p1, p2]; field_simp; ring
  refine ⟨(dP.log hP).congr_deriv (by simp only [ee, p1, p2]; field_simp; ring), (d2.sub d1).congr_deriv ?_, d2, d1⟩
  simp only [kzz, kzD, kDD, ee]; ring

/-- After Lemma 3: along a way with the first derivatives `(z', D')` and the second `(z'', D'')` minus the second derivative of `log P` is
`k_zz z'² + 2 k_zD z' D' + k_DD D'² - e z'' - p₂ D''`. -/
theorem second_on_way {Z Z' Δ Δ' : ℝ → ℝ} {z₂ D₂ τ : ℝ} (hz : HasDerivAt Z (Z' τ) τ) (hz' : HasDerivAt Z' z₂ τ) (hd : HasDerivAt Δ (Δ' τ) τ)
    (hd' : HasDerivAt Δ' D₂ τ) (hD : 0 < Δ τ) :
    HasDerivAt (fun τ => ee L (Z τ) (Δ τ) * Z' τ + p2 L (Z τ) (Δ τ) * Δ' τ) (-(kzz L (Z τ) (Δ τ) * Z' τ ^ 2 + 2 * kzD L (Z τ) (Δ τ) * (Z' τ * Δ' τ) +
      kDD L (Z τ) (Δ τ) * Δ' τ ^ 2 - ee L (Z τ) (Δ τ) * z₂ - p2 L (Z τ) (Δ τ) * D₂)) τ := by
  obtain ⟨-, h1, h2, -⟩ := slopes_on_way (L := L) hz hd hD
  exact ((h1.mul hz').add (h2.mul hd')).congr_deriv (by ring)

/-- **Lemma 3 (a)** of offset_bounds.rst: the slopes of `log P` in `z` and in `D` are `e` and `p₂`, and minus its second derivatives are `k_zz`, `k_zD` (either way) and `k_DD`,
each 0 or more. -/
theorem between_slopes (hD : 0 < D) :
    HasDerivAt (fun z => log (pP L z D)) (ee L z D) z ∧ HasDerivAt (fun D => log (pP L z D)) (p2 L z D) D ∧
      HasDerivAt (fun z => ee L z D) (-kzz L z D) z ∧ HasDerivAt (fun D => ee L z D) (-kzD L z D) D ∧ HasDerivAt (fun z => p2 L z D) (-kzD L z D) z ∧
      HasDerivAt (fun D => p2 L z D) (-kDD L z D) D ∧ 0 ≤ kzz L z D ∧ 0 ≤ kzD L z D ∧ 0 ≤ kDD L z D := by
  obtain ⟨a1, a2, a3, -⟩ := slopes_on_way (L := L) (Z := fun z => z) (Δ := fun _ => D) (hasDerivAt_id' z) (hasDerivAt_const z D) hD
  obtain ⟨b1, b2, b3, -⟩ := slopes_on_way (L := L) (Z := fun _ => z) (Δ := fun D => D) (hasDerivAt_const D z) (hasDerivAt_id' D) hD
  simp only [mul_one, mul_zero, add_zero, zero_add] at a1 a2 a3 b1 b2 b3
  obtain ⟨c1, c2⟩ := ee_between (L := L) (z := z) hD
  have q1 := p1_pos (L := L) (z := z) hD
  have q2 := p2_pos (L := L) (z := z) hD
  refine ⟨a1, b1, a2, b2, a3, b3, ?_, mul_nonneg q2.le (by linarith), mul_nonneg q2.le (by linarith [p2_above (L := L) (z := z) hD])⟩
  -- `k_zz = p₂ (e - s₂) + p₁ (s₁ - e)`
  have e : kzz L z D = p2 L z D * (ee L z D - L.h' (z + D)) + p1 L z D * (L.h' z - ee L z D) := by unfold kzz ee; ring
  rw [e]
  exact add_nonneg (mul_nonneg q2.le (by linarith)) (mul_nonneg q1.le (by linarith))

/-- **Lemma 3 (b)** of offset_bounds.rst: as `z` rises `p₁` does not fall and `p₂` and `e` do not rise; as `D` rises none of the three rises. -/
theorem between_monotone : (∀ D, 0 < D → Monotone (fun z => p1 L z D) ∧ Antitone (fun z => p2 L z D) ∧ Antitone fun z => ee L z D) ∧
    ∀ z, AntitoneOn (fun D => p1 L z D) (Ioi 0) ∧ AntitoneOn (fun D => p2 L z D) (Ioi 0) ∧ AntitoneOn (fun D => ee L z D) (Ioi 0) := by
  constructor
  · intro D hD
    have s (z : ℝ) := between_slopes (L := L) (z := z) hD
    have d1 (z : ℝ) : HasDerivAt (fun z => p1 L z D) (p1 L z D * (L.h' z - ee L z D)) z := by
      have := (slopes_on_way (L := L) (Z := fun z => z) (Δ := fun _ => D) (hasDerivAt_id' z) (hasDerivAt_const z D) hD).2.2.2
      simpa only [mul_one, mul_zero, sub_zero] using this
    refine ⟨monotone_of_hasDerivAt_nonneg d1 fun z => mul_nonneg (p1_pos hD).le (by linarith [(ee_between (L := L) (z := z) hD).2]),
      antitone_of_hasDerivAt_nonpos (fun z => (s z).2.2.2.2.1) fun z => neg_nonpos.mpr (s z).2.2.2.2.2.2.2.1,
      antitone_of_hasDerivAt_nonpos (fun z => (s z).2.2.1) fun z => neg_nonpos.mpr (s z).2.2.2.2.2.2.1⟩
  · intro z
    have s {D : ℝ} (hD : D ∈ Ioi (0 : ℝ)) := between_slopes (L := L) (z := z) hD
    have d1 {D : ℝ} (hD : D ∈ Ioi (0 : ℝ)) : HasDerivAt (fun D => p1 L z D) (-(p1 L z D * p2 L z D)) D := by
      have := (slopes_on_way (L := L) (Z := fun _ => z) (Δ := fun D => D) (hasDerivAt_const D z) (hasDerivAt_id' D) hD).2.2.2
      simpa only [mul_one, mul_zero, zero_sub] using this
    have anti {f f' : ℝ → ℝ} (h : ∀ D ∈ Ioi (0 : ℝ), HasDerivAt f (f' D) D) (h0 : ∀ D ∈ Ioi (0 : ℝ), f' D ≤ 0) : AntitoneOn f (Ioi 0) :=
      antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ioi 0) (fun D hD => (h D hD).continuousAt.continuousWithinAt)
        (fun D hD => (h D (interior_subset hD)).hasDerivWithinAt) fun D hD => h0 D (interior_subset hD)
    exact ⟨anti (fun D hD => d1 hD) fun D hD => neg_nonpos.mpr (mul_pos (p1_pos hD) (p2_pos hD)).le,
      anti (fun D hD => (s hD).2.2.2.2.2.1) fun D hD => neg_nonpos.mpr (s hD).2.2.2.2.2.2.2.2,
      anti (fun D hD => (s hD).2.2.2.1) fun D hD => neg_nonpos.mpr (s hD).2.2.2.2.2.2.2.1⟩

/-! ## As means -/

lemma mean_of_slope {g G : ℝ → ℝ} (h : ∀ y, HasDerivAt G (L.φ y * g y) y) (hc : Continuous fun y => L.φ y * g y) :
    mean L z D g = (G (z + D) - G z) / pP L z D := by
  rw [mean, intervalIntegral.integral_eq_sub_of_hasDerivAt (fun y _ => h y) (hc.intervalIntegrable _ _)]

lemma mean_mono (hD : 0 < D) {g g' : ℝ → ℝ} (hg : Continuous g) (hg' : Continuous g') (h : ∀ y ∈ Icc z (z + D), g y ≤ g' y) : mean L z D g ≤ mean L z D g' := by
  refine div_le_div_of_nonneg_right ?_ (pP_pos hD).le
  exact intervalIntegral.integral_mono_on (by linarith) ((L.continuous_φ.mul hg).intervalIntegrable _ _) ((L.continuous_φ.mul hg').intervalIntegrable _ _)
    fun y hy => mul_le_mul_of_nonneg_left (h y hy) (L.φ_pos y).le

lemma mean_const (hD : 0 < D) (c : ℝ) : mean L z D (fun _ => c) = c := by
  rw [mean_of_slope (G := fun y => L.F y * c) (fun y => (L.hasDeriv_F y).mul_const c) (L.continuous_φ.mul continuous_const), ← sub_mul]
  have := (pP_pos (L := L) (z := z) hD).ne'
  unfold pP at *; field_simp

variable {u : ℝ → ℝ}

/-- **Lemma 3 (a)** of offset_bounds.rst, the means: `e` is the mean of the slope `s` of the log density over the ages between, and `k_zz` is the mean of `u` less the
variance of `s`. -/
theorem between_means (hu : ∀ y, HasDerivAt L.h' (-u y) y) (cu : Continuous u) :
    ee L z D = mean L z D L.h' ∧ kzz L z D = mean L z D u - (mean L z D (fun y => L.h' y ^ 2) - mean L z D L.h' ^ 2) := by
  have cs : Continuous L.h' := continuous_iff_continuousAt.mpr fun y => (hu y).continuousAt
  have e1 : mean L z D L.h' = ee L z D := by
    rw [mean_of_slope (G := L.φ) L.hasDeriv_φ (L.continuous_φ.mul cs), ee_is]
  have e2 : mean L z D (fun y => L.h' y ^ 2) - mean L z D u = (L.φ (z + D) * L.h' (z + D) - L.φ z * L.h' z) / pP L z D := by
    have := mean_of_slope (L := L) (z := z) (D := D) (g := fun y => L.h' y ^ 2 - u y) (G := fun y => L.φ y * L.h' y)
      (fun y => ((L.hasDeriv_φ y).mul (hu y)).congr_deriv (by ring)) (L.continuous_φ.mul ((cs.pow 2).sub cu))
    rw [← this]
    unfold mean
    have i1 : IntervalIntegrable (fun y => L.φ y * L.h' y ^ 2) volume z (z + D) := (L.continuous_φ.mul (cs.pow 2)).intervalIntegrable _ _
    have i2 : IntervalIntegrable (fun y => L.φ y * u y) volume z (z + D) := (L.continuous_φ.mul cu).intervalIntegrable _ _
    have k := intervalIntegral.integral_sub i1 i2
    simp only [mul_sub]
    rw [← sub_div, k]
  refine ⟨e1.symm, ?_⟩
  have e3 : (L.φ (z + D) * L.h' (z + D) - L.φ z * L.h' z) / pP L z D = p2 L z D * L.h' (z + D) - p1 L z D * L.h' z := by unfold p1 p2; ring
  rw [e1]
  rw [e3] at e2
  unfold kzz
  have e4 : ee L z D = p2 L z D - p1 L z D := rfl
  linear_combination e2 - L.h' (z + D) * e4

/-- **Lemma 3 (c)** of offset_bounds.rst: `s₂ ≤ e ≤ s₁`, `0 ≤ s₁ - s₂ ≤ D U` and `m - (s₁ - s₂)² / 4 ≤ k_zz ≤ U`, with `u` between `m` and `U` over the ages between. -/
theorem between_ranges (hD : 0 < D) (hu : ∀ y, HasDerivAt L.h' (-u y) y) (cu : Continuous u) {m U : ℝ} (hm : ∀ y ∈ Icc z (z + D), m ≤ u y) (hU : ∀ y ∈ Icc z (z + D), u y ≤ U) :
    L.h' (z + D) ≤ ee L z D ∧ ee L z D ≤ L.h' z ∧ 0 ≤ L.h' z - L.h' (z + D) ∧ L.h' z - L.h' (z + D) ≤ D * U ∧
      m - (L.h' z - L.h' (z + D)) ^ 2 / 4 ≤ kzz L z D ∧ kzz L z D ≤ U := by
  have cs : Continuous L.h' := continuous_iff_continuousAt.mpr fun y => (hu y).continuousAt
  obtain ⟨b1, b2⟩ := ee_between (L := L) (z := z) hD
  obtain ⟨e1, e2⟩ := between_means (L := L) (z := z) (D := D) hu cu
  have hle : z ≤ z + D := by linarith
  refine ⟨b1.le, b2.le, by linarith, ?_, ?_⟩
  · have := (convex_Icc z (z + D)).image_sub_le_mul_sub_of_deriv_le (f := fun y => -L.h' y) cs.neg.continuousOn (C := U)
      (fun y _ => (hu y).neg.differentiableAt.differentiableWithinAt) (fun y hy => (HasDerivAt.deriv (show HasDerivAt (fun y => -L.h' y) (u y) y from (hu y).neg.congr_deriv (neg_neg _))).trans_le (hU y (interior_subset hy)))
      z (left_mem_Icc.mpr hle) (z + D) (right_mem_Icc.mpr hle) hle
    linarith
  · have a1 : m ≤ mean L z D u := by rw [← mean_const (L := L) (z := z) hD m]; exact mean_mono hD continuous_const cu hm
    have a2 : mean L z D u ≤ U := (mean_mono hD cu continuous_const hU).trans_eq (mean_const hD U)
    set A := mean L z D L.h' with hA
    -- a variance is not below 0
    have lin (a b c : ℝ) : mean L z D (fun y => a * L.h' y ^ 2 + b * L.h' y + c) = a * mean L z D (fun y => L.h' y ^ 2) + b * A + c := by
      have i1 : IntervalIntegrable (fun y => L.φ y * L.h' y ^ 2) volume z (z + D) := (L.continuous_φ.mul (cs.pow 2)).intervalIntegrable _ _
      have i2 : IntervalIntegrable (fun y => L.φ y * L.h' y) volume z (z + D) := (L.continuous_φ.mul cs).intervalIntegrable _ _
      have i3 := L.continuous_φ.intervalIntegrable (μ := volume) z (z + D)
      have e : (fun y => L.φ y * (a * L.h' y ^ 2 + b * L.h' y + c)) = fun y => a * (L.φ y * L.h' y ^ 2) + b * (L.φ y * L.h' y) + c * L.φ y := by funext y; ring
      have k : (∫ y in z..(z + D), L.φ y) = pP L z D := intervalIntegral.integral_eq_sub_of_hasDerivAt (fun y _ => L.hasDeriv_F y) i3
      have hP := (pP_pos (L := L) (z := z) hD).ne'
      rw [hA]
      unfold mean
      rw [e, intervalIntegral.integral_add ((i1.const_mul a).add (i2.const_mul b)) (i3.const_mul c), intervalIntegral.integral_add (i1.const_mul a) (i2.const_mul b),
        intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul, k]
      field_simp
    have v0 : 0 ≤ mean L z D (fun y => L.h' y ^ 2) - A ^ 2 := by
      have h := mean_mono (L := L) (z := z) hD (g := fun _ => 0) (g' := fun y => 1 * L.h' y ^ 2 + -(2 * A) * L.h' y + A ^ 2) continuous_const (by fun_prop)
        fun y _ => by nlinarith [sq_nonneg (L.h' y - A)]
      rw [mean_const hD, lin] at h; linarith
    have v1 : mean L z D (fun y => L.h' y ^ 2) - A ^ 2 ≤ (L.h' z - L.h' (z + D)) ^ 2 / 4 := by
      have h := mean_mono (L := L) (z := z) hD (g := fun y => 1 * L.h' y ^ 2 + -(L.h' z + L.h' (z + D)) * L.h' y + L.h' z * L.h' (z + D)) (g' := fun _ => 0) (by fun_prop) continuous_const
        fun y hy => by
          have h1 := L.falls.antitone hy.1
          have h2 := L.falls.antitone hy.2
          nlinarith [mul_nonneg (sub_nonneg.mpr h1) (sub_nonneg.mpr h2)]
      rw [mean_const hD, lin] at h
      nlinarith [sq_nonneg (2 * A - L.h' z - L.h' (z + D))]
    rw [e2]; constructor <;> linarith

/-! ## The distance of two times in the two coordinates -/

/-- After Lemma 3, the coordinate `q`: with `w = d + e^(-q)` and `w' = d' + e^(-q)`, `0 ≤ d < d'`, the distance `log (w' / w)` rises with `q`; its slope is `r - r' = r (d' - d) / w'`
and its second `-(r - r') (1 - r - r')`. -/
theorem distance_near {d d' q : ℝ} (hw : 0 < d + exp (-q)) (hd : d < d') :
    let r := fun d q => exp (-q) / (d + exp (-q))
    HasDerivAt (fun q => log ((d' + exp (-q)) / (d + exp (-q)))) (r d q - r d' q) q ∧ r d q - r d' q = r d q * (d' - d) / (d' + exp (-q)) ∧ 0 < r d q - r d' q ∧
      HasDerivAt (fun q => r d q - r d' q) (-((r d q - r d' q) * (1 - r d q - r d' q))) q := by
  intro r
  have hw' : 0 < d' + exp (-q) := by linarith
  have he := exp_pos (-q)
  have dw (d : ℝ) : HasDerivAt (fun q => d + exp (-q)) (-exp (-q)) q := ((hasDerivAt_neg q).exp.const_add d).congr_deriv (by ring)
  have dr {d : ℝ} (h : 0 < d + exp (-q)) : HasDerivAt (fun q => r d q) (-(r d q * (1 - r d q))) q := by
    refine (((hasDerivAt_neg q).exp).div (dw d) h.ne').congr_deriv ?_
    simp only [r]; field_simp; ring
  have e : r d q - r d' q = r d q * (d' - d) / (d' + exp (-q)) := by simp only [r]; field_simp; ring
  refine ⟨?_, e, ?_, ((dr hw).sub (dr hw')).congr_deriv (by ring)⟩
  · have := ((dw d').div (dw d) hw.ne').log (div_pos hw' hw).ne'
    refine this.congr_deriv ?_
    simp only [Pi.div_apply, r]; field_simp; ring
  · rw [e]; have : 0 < d' - d := sub_pos.mpr hd
    simp only [r]; positivity

lemma kernel_moves {a b s : ℝ} (hab : a ≤ b) (h : ∀ v ∈ Icc a b, 0 < 1 + s * v) (j : ℕ) :
    HasDerivAt (fun s => ∫ v in a..b, v ^ j / (1 + s * v) ^ (j + 1)) (∫ v in a..b, -((j + 1) * v ^ (j + 1) / (1 + s * v) ^ (j + 2))) s := by
  -- the denominators stay away from 0 near `s`
  obtain ⟨m, hm, low⟩ : ∃ m > 0, ∀ v ∈ Icc a b, m ≤ 1 + s * v := by
    obtain ⟨v₀, hv₀, hmin⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr hab) (show ContinuousOn (fun v => 1 + s * v) (Icc a b) by fun_prop)
    exact ⟨_, h v₀ hv₀, fun v hv => hmin hv⟩
  set B := |a| + |b| + 1 with hB
  have B0 : 0 < B := by positivity
  have vB {v : ℝ} (hv : v ∈ Icc a b) : |v| ≤ B := by
    rw [abs_le]; constructor
    · linarith [neg_abs_le a, abs_nonneg b, hv.1]
    · linarith [le_abs_self b, abs_nonneg a, hv.2]
  set δ := m / (2 * B) with hδ
  have δ0 : 0 < δ := by positivity
  have near {s' v : ℝ} (hs : s' ∈ Metric.ball s δ) (hv : v ∈ Icc a b) : m / 2 ≤ 1 + s' * v := by
    rw [Metric.mem_ball, Real.dist_eq] at hs
    have h1 : |(s' - s) * v| ≤ δ * B := by rw [abs_mul]; exact mul_le_mul hs.le (vB hv) (abs_nonneg _) δ0.le
    have h2 : δ * B = m / 2 := by rw [hδ]; field_simp
    have h3 := (abs_le.mp h1).1
    have := low v hv
    nlinarith
  have ne {s' v : ℝ} (hs : s' ∈ Metric.ball s δ) (hv : v ∈ Icc a b) : 0 < 1 + s' * v := (half_pos hm).trans_le (near hs hv)
  have cont {s' : ℝ} (hs : s' ∈ Metric.ball s δ) (k l : ℕ) (c : ℝ) : ContinuousOn (fun v : ℝ => c * v ^ k / (1 + s' * v) ^ l) (uIcc a b) := by
    rw [uIcc_of_le hab]
    have c1 : ContinuousOn (fun v : ℝ => c * v ^ k) (Icc a b) := (continuous_const.mul (continuous_pow k)).continuousOn
    have c2 : ContinuousOn (fun v : ℝ => (1 + s' * v) ^ l) (Icc a b) := ((continuous_const.add (continuous_const.mul continuous_id)).pow l).continuousOn
    exact c1.div c2 fun v hv => pow_ne_zero _ (ne hs hv).ne'
  have ms := Metric.mem_ball_self (x := s) δ0
  have toIcc {v : ℝ} (hv : v ∈ uIoc a b) : v ∈ Icc a b := by have := uIoc_subset_uIcc hv; rwa [uIcc_of_le hab] at this
  have one (k l : ℕ) (s' : ℝ) : (fun v : ℝ => 1 * v ^ k / (1 + s' * v) ^ l) = fun v => v ^ k / (1 + s' * v) ^ l := by funext v; rw [one_mul]
  have a1 : ∀ᶠ s' in 𝓝 s, AEStronglyMeasurable (fun v => v ^ j / (1 + s' * v) ^ (j + 1)) (volume.restrict (uIoc a b)) := by
    filter_upwards [Metric.ball_mem_nhds s δ0] with s' hs
    have := (cont hs j (j + 1) 1).mono (uIoc_subset_uIcc)
    rw [one] at this
    exact this.aestronglyMeasurable measurableSet_uIoc
  have a2 : IntervalIntegrable (fun v => v ^ j / (1 + s * v) ^ (j + 1)) volume a b := by
    have := (cont ms j (j + 1) 1).intervalIntegrable (μ := volume)
    rwa [one] at this
  have a3 : AEStronglyMeasurable (fun v => -((j + 1) * v ^ (j + 1) / (1 + s * v) ^ (j + 2))) (volume.restrict (uIoc a b)) :=
    ((cont ms (j + 1) (j + 2) (j + 1)).neg.mono uIoc_subset_uIcc).aestronglyMeasurable measurableSet_uIoc
  have a4 : ∀ᵐ v ∂volume, v ∈ uIoc a b → ∀ s' ∈ Metric.ball s δ, ‖-((j + 1) * v ^ (j + 1) / (1 + s' * v) ^ (j + 2))‖ ≤ (j + 1) * B ^ (j + 1) / (m / 2) ^ (j + 2) := by
    refine Eventually.of_forall fun v hv s' hs => ?_
    have p := near hs (toIcc hv)
    have p0 := ne hs (toIcc hv)
    have j0 : (0 : ℝ) < j + 1 := by positivity
    rw [norm_neg, norm_div, norm_mul, norm_pow, norm_pow, norm_eq_abs, norm_eq_abs, norm_eq_abs, abs_of_pos p0, abs_of_pos j0]
    exact div_le_div₀ (by positivity) (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (abs_nonneg _) (vB (toIcc hv)) _) j0.le) (pow_pos (half_pos hm) _)
      (pow_le_pow_left₀ (half_pos hm).le p _)
  have a5 : ∀ᵐ v ∂volume, v ∈ uIoc a b → ∀ s' ∈ Metric.ball s δ, HasDerivAt (fun s => v ^ j / (1 + s * v) ^ (j + 1)) (-((j + 1) * v ^ (j + 1) / (1 + s' * v) ^ (j + 2))) s' := by
    refine Eventually.of_forall fun v hv s' hs => ?_
    have p0 := (ne hs (toIcc hv)).ne'
    have hl : HasDerivAt (fun s => 1 + s * v) v s' := by simpa using ((hasDerivAt_id' s').mul_const v).const_add 1
    refine ((hasDerivAt_const s' (v ^ j)).div (hl.pow (j + 1)) (pow_ne_zero _ p0)).congr_deriv ?_
    simp only [Pi.pow_apply, Nat.add_sub_cancel]; push_cast; field_simp; ring
  exact (intervalIntegral.hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume) (a := a) (b := b) (F := fun s v => v ^ j / (1 + s * v) ^ (j + 1))
    (F' := fun s v => -((j + 1) * v ^ (j + 1) / (1 + s * v) ^ (j + 2))) (x₀ := s) (bound := fun _ => (j + 1) * B ^ (j + 1) / (m / 2) ^ (j + 2))
    (Metric.ball_mem_nhds s δ0) a1 a2 a3 a4 intervalIntegrable_const a5).2

/-- After Lemma 3, the far coordinate: `y' - y` and its first two derivatives in `s` are the integrals from the first time to the second of `1 / (1 + s d)`, `-d / (1 + s d)²` and
`2 d² / (1 + s d)³`. -/
theorem distance_far {a b s : ℝ} (hab : a ≤ b) (h : ∀ v ∈ Icc a b, 0 < 1 + s * v) :
    (s ≠ 0 → ∫ v in a..b, 1 / (1 + s * v) = log (1 + s * b) / s - log (1 + s * a) / s) ∧ (s = 0 → ∫ v in a..b, 1 / (1 + s * v) = b - a) ∧
      HasDerivAt (fun s => ∫ v in a..b, 1 / (1 + s * v)) (∫ v in a..b, -(v / (1 + s * v) ^ 2)) s ∧
      HasDerivAt (fun s => ∫ v in a..b, -(v / (1 + s * v) ^ 2)) (∫ v in a..b, 2 * v ^ 2 / (1 + s * v) ^ 3) s := by
  refine ⟨fun hs => ?_, fun hs => by simp [hs], ?_, ?_⟩
  · have d (v : ℝ) (hv : v ∈ uIcc a b) : HasDerivAt (fun v => log (1 + s * v) / s) (1 / (1 + s * v)) v := by
      rw [uIcc_of_le hab] at hv
      have hl : HasDerivAt (fun v => 1 + s * v) s v := by simpa using ((hasDerivAt_id' v).const_mul s).const_add 1
      refine ((hl.log (h v hv).ne').div_const s).congr_deriv ?_
      field_simp
    refine intervalIntegral.integral_eq_sub_of_hasDerivAt d (ContinuousOn.intervalIntegrable ?_)
    rw [uIcc_of_le hab]
    exact continuousOn_const.div (continuous_const.add (continuous_const.mul continuous_id)).continuousOn fun v hv => (h v hv).ne'
  · have := kernel_moves hab h 0
    simpa using this
  · have := (kernel_moves hab h 1).neg
    refine (this.congr_deriv ?_).congr_of_eventuallyEq (Eventually.of_forall fun s => ?_)
    · rw [← intervalIntegral.integral_neg]
      refine intervalIntegral.integral_congr fun v _ => ?_
      simp only [neg_neg]; try norm_num
    · simp only [Pi.neg_apply, intervalIntegral.integral_neg, pow_one]; try norm_num

/-- "They are taken as differences, and as the width times the range of these": an integral is between the width times any bounds of what is under it. -/
theorem width_times_range {a b lo hi : ℝ} {f : ℝ → ℝ} (hab : a ≤ b) (hf : ContinuousOn f (Icc a b)) (h1 : ∀ v ∈ Icc a b, lo ≤ f v) (h2 : ∀ v ∈ Icc a b, f v ≤ hi) :
    (b - a) * lo ≤ ∫ v in a..b, f v ∧ ∫ v in a..b, f v ≤ (b - a) * hi := by
  have i : IntervalIntegrable f volume a b := ContinuousOn.intervalIntegrable (by rwa [uIcc_of_le hab])
  have c1 := intervalIntegral.integral_mono_on hab intervalIntegrable_const i h1
  have c2 := intervalIntegral.integral_mono_on hab i intervalIntegrable_const h2
  rw [intervalIntegral.integral_const, smul_eq_mul] at c1 c2
  exact ⟨c1, c2⟩

/-! ## `log P` as it is worked out -/

open OffsetsMixturesHeld in
/-- The last paragraph of the section, for a Weibull and a LogLogistic: `log P = -e^z + log (1 - e^(-e^z (e^D - 1)))`, and
`log P = log F₀(z + D) + log S₀(z) + log (1 - e^(-D))`. -/
theorem log_between (hD : 0 < D) : log (pP (stdLaw .smallest) z D) = -exp z + log (1 - exp (-(exp z * (exp D - 1)))) ∧
    log (pP (stdLaw .logistic) z D) = log ((stdLaw .logistic).F (z + D)) + log (1 - (stdLaw .logistic).F z) + log (1 - exp (-D)) := by
  have h1 : 1 < exp D := one_lt_exp_iff.mpr hD
  constructor
  · have p : 0 < 1 - exp (-(exp z * (exp D - 1))) := sub_pos.mpr (exp_lt_one_iff.mpr (by have := mul_pos (exp_pos z) (sub_pos.mpr h1); linarith))
    have e : pP (stdLaw .smallest) z D = exp (-exp z) * (1 - exp (-(exp z * (exp D - 1)))) := by
      change (1 - exp (-exp (z + D))) - (1 - exp (-exp z)) = _
      rw [mul_sub, mul_one, ← exp_add, exp_add z D]
      have : -exp z + -(exp z * (exp D - 1)) = -(exp z * exp D) := by ring
      rw [this]; ring
    rw [e, log_mul (exp_pos _).ne' p.ne', log_exp]
  · have q1 : 0 < 1 - exp (-D) := sub_pos.mpr (exp_lt_one_iff.mpr (by linarith))
    have a := (stdLaw .logistic).F_pos (z + D)
    have b := sub_pos.mpr ((stdLaw .logistic).F_lt_one z)
    rw [← log_mul a.ne' b.ne', ← log_mul (mul_pos a b).ne' q1.ne']
    congr 1
    change (1 + exp (-(z + D)))⁻¹ - (1 + exp (-z))⁻¹ = (1 + exp (-(z + D)))⁻¹ * (1 - (1 + exp (-z))⁻¹) * (1 - exp (-D))
    have e : exp (-(z + D)) = exp (-z) * exp (-D) := by rw [← exp_add]; congr 1; ring
    rw [e]
    have := exp_pos (-z)
    have := exp_pos (-D)
    field_simp; ring

/-- And for a LogNormal, from the logs of `F₀` or of `S₀` at the two ends. -/
theorem log_between_logs : log (pP L z D) = log (exp (log (L.F (z + D))) - exp (log (L.F z))) ∧
    log (pP L z D) = log (exp (log (1 - L.F z)) - exp (log (1 - L.F (z + D)))) := by
  rw [exp_log (L.F_pos _), exp_log (L.F_pos _), exp_log (sub_pos.mpr (L.F_lt_one _)), exp_log (sub_pos.mpr (L.F_lt_one _))]
  refine ⟨rfl, ?_⟩
  unfold pP; congr 1; ring

end Surpyval.OffsetBoundsBetween

#print axioms Surpyval.OffsetBoundsBetween.slopes_on_way
#print axioms Surpyval.OffsetBoundsBetween.second_on_way
#print axioms Surpyval.OffsetBoundsBetween.between_slopes
#print axioms Surpyval.OffsetBoundsBetween.between_monotone
#print axioms Surpyval.OffsetBoundsBetween.between_means
#print axioms Surpyval.OffsetBoundsBetween.between_ranges
#print axioms Surpyval.OffsetBoundsBetween.distance_near
#print axioms Surpyval.OffsetBoundsBetween.log_between
#print axioms Surpyval.OffsetBoundsBetween.log_between_logs
#print axioms Surpyval.OffsetBoundsBetween.distance_far
#print axioms Surpyval.OffsetBoundsBetween.width_times_range
