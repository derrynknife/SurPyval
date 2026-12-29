import SurpyvalProofs.FirstPageLaw

/-!
# Bounds of a model with an offset: a unit that failed between two times (`docs/proofs/offset_bounds.rst`, Lemma 3)

`L` is the law of `z`: `φ = exp h` its density (`f₀` of the page), `F` the chance to be below, `h'` the slope of `log f₀` (`s` of the page) and `u` minus the slope of that.
`P z D` is the chance of a value between `z` and `z + D`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.OffsetBoundsPairs

open FirstPageLaw

variable (L : Law)

/-- `P` of the page. -/
noncomputable def P (z D : ℝ) : ℝ := L.F (z + D) - L.F z
/-- `p₁`, -/
noncomputable def p₁ (z D : ℝ) : ℝ := L.φ z / P L z D
/-- `p₂`, -/
noncomputable def p₂ (z D : ℝ) : ℝ := L.φ (z + D) / P L z D
/-- and `e`. -/
noncomputable def e (z D : ℝ) : ℝ := p₂ L z D - p₁ L z D
/-- `k_zz`, -/
noncomputable def kzz (z D : ℝ) : ℝ := e L z D * (e L z D - L.h' (z + D)) + p₁ L z D * (L.h' z - L.h' (z + D))
/-- `k_zD` -/
noncomputable def kzD (z D : ℝ) : ℝ := p₂ L z D * (e L z D - L.h' (z + D))
/-- and `k_DD`. -/
noncomputable def kDD (z D : ℝ) : ℝ := p₂ L z D * (p₂ L z D - L.h' (z + D))

/-- The mean of `f` under the density `f₀ / P` on `(z, z + D)`: `E f` of the page. -/
noncomputable def mean (f : ℝ → ℝ) (z D : ℝ) : ℝ := (∫ w in z..z + D, L.φ w * f w) / P L z D

variable {L} {z D : ℝ}

lemma P_pos (hD : 0 < D) : 0 < P L z D := sub_pos.2 (L.F_mono (by linarith))

lemma p₁_pos (hD : 0 < D) : 0 < p₁ L z D := div_pos (L.φ_pos _) (P_pos hD)
lemma p₂_pos (hD : 0 < D) : 0 < p₂ L z D := div_pos (L.φ_pos _) (P_pos hD)

/-- **Lemma 3 (c)** of offset_bounds.rst, `s₂ ≤ e ≤ s₁`. -/
theorem pair_between (hD : 0 < D) : L.h' (z + D) < e L z D ∧ e L z D < L.h' z := by
  obtain ⟨h1, h2⟩ := L.rise (show z < z + D by linarith)
  have hP := P_pos (L := L) (z := z) hD
  have he : e L z D = (L.φ (z + D) - L.φ z) / P L z D := by rw [e, p₁, p₂, ← sub_div]
  rw [he]
  exact ⟨(lt_div_iff₀ hP).2 h1, (div_lt_iff₀ hP).2 h2⟩

/-- **Lemma 3 (a)** of offset_bounds.rst, "each 0 or more". -/
theorem pair_bends_nonneg (hD : 0 < D) : 0 ≤ kzz L z D ∧ 0 ≤ kzD L z D ∧ 0 ≤ kDD L z D := by
  obtain ⟨h1, h2⟩ := pair_between (L := L) (z := z) hD
  have a1 := p₁_pos (L := L) (z := z) hD
  have a2 := p₂_pos (L := L) (z := z) hD
  have h3 : L.h' (z + D) < L.h' z := h1.trans h2
  refine ⟨?_, mul_nonneg a2.le (sub_pos.2 h1).le, ?_⟩
  · -- `e (e - s₂) + p₁ (s₁ - s₂) = p₂ (e - s₂) + p₁ (s₁ - e)`
    have : kzz L z D = p₂ L z D * (e L z D - L.h' (z + D)) + p₁ L z D * (L.h' z - e L z D) := by rw [kzz, e]; ring
    rw [this]
    exact add_nonneg (mul_nonneg a2.le (sub_pos.2 h1).le) (mul_nonneg a1.le (sub_pos.2 h2).le)
  · refine mul_nonneg a2.le ?_
    have : e L z D = p₂ L z D - p₁ L z D := rfl
    linarith

/-! ## (a) The slopes -/

section Slopes

variable {a b : ℝ → ℝ} {t a' b' : ℝ}

/-- The slope of the log of `P` along a way. -/
lemma log_P_way (hD : 0 < b t) (ha : HasDerivAt a a' t) (hb : HasDerivAt b b' t) :
    HasDerivAt (fun t => log (P L (a t) (b t))) (e L (a t) (b t) * a' + p₂ L (a t) (b t) * b') t := by
  have hP := P_pos (L := L) (z := a t) hD
  have d1 := (L.hasDeriv_F (a t + b t)).comp t (ha.fun_add hb)
  have d2 := (L.hasDeriv_F (a t)).comp t ha
  refine ((d1.sub d2).log hP.ne').congr_deriv ?_
  show _ / P L (a t) (b t) = _
  rw [e, p₁, p₂]; field_simp; ring

/-- The slope of a density over `P` along a way. -/
lemma ratio_way (hD : 0 < b t) (ha : HasDerivAt a a' t) (hb : HasDerivAt b b' t) :
    HasDerivAt (fun t => p₁ L (a t) (b t)) (p₁ L (a t) (b t) * (L.h' (a t) * a' - (e L (a t) (b t) * a' + p₂ L (a t) (b t) * b'))) t ∧
      HasDerivAt (fun t => p₂ L (a t) (b t)) (p₂ L (a t) (b t) * (L.h' (a t + b t) * (a' + b') - (e L (a t) (b t) * a' + p₂ L (a t) (b t) * b'))) t := by
  have hP := P_pos (L := L) (z := a t) hD
  have hP' : L.F (a t + b t) - L.F (a t) ≠ 0 := hP.ne'
  have d1 := (L.hasDeriv_F (a t + b t)).comp t (ha.fun_add hb)
  have d2 := (L.hasDeriv_F (a t)).comp t ha
  have d3 := (L.hasDeriv_φ (a t)).comp t ha
  have d4 := (L.hasDeriv_φ (a t + b t)).comp t (ha.fun_add hb)
  constructor
  · refine (d3.div (d1.sub d2) hP').congr_deriv ?_
    simp only [Function.comp_apply, Pi.sub_apply, e, p₁, p₂, P]; field_simp; ring
  · refine (d4.div (d1.sub d2) hP').congr_deriv ?_
    simp only [Function.comp_apply, Pi.sub_apply, e, p₁, p₂, P]; field_simp; ring

/-- After **Lemma 3** of offset_bounds.rst: along a way with the first derivatives `(z', D')` and the second `(z'', D'')` minus the second derivative of `log P` is
`k_zz z'² + 2 k_zD z' D' + k_DD D'² - e z'' - p₂ D''`. -/
theorem pair_way {α β : ℝ → ℝ} {a'' b'' : ℝ} (hD : 0 < b t) (ha : HasDerivAt a (α t) t) (hb : HasDerivAt b (β t) t) (ha' : HasDerivAt α a'' t)
    (hb' : HasDerivAt β b'' t) : HasDerivAt (fun t => e L (a t) (b t) * α t + p₂ L (a t) (b t) * β t)
      (-(kzz L (a t) (b t) * α t ^ 2 + 2 * kzD L (a t) (b t) * (α t * β t) + kDD L (a t) (b t) * β t ^ 2 - e L (a t) (b t) * a'' - p₂ L (a t) (b t) * b'')) t := by
  obtain ⟨r1, r2⟩ := ratio_way (L := L) hD ha hb
  refine (((r2.sub r1).mul ha').add (r2.mul hb')).congr_deriv ?_
  simp only [Pi.sub_apply, kzz, kzD, kDD, e]; ring

end Slopes

/-- **Lemma 3 (a)** of offset_bounds.rst: the slopes of `log P` in `z` and in `D` are `e` and `p₂`, ... -/
theorem pair_slopes (hD : 0 < D) : HasDerivAt (fun z => log (P L z D)) (e L z D) z ∧ HasDerivAt (fun D => log (P L z D)) (p₂ L z D) D :=
  ⟨by simpa using log_P_way (L := L) (t := z) hD (hasDerivAt_id z) (hasDerivAt_const z D),
    by simpa using log_P_way (L := L) (t := D) hD (hasDerivAt_const D z) (hasDerivAt_id D)⟩

/-- ... and minus its second derivatives are `k_zz`, `k_zD` (both ways) and `k_DD`. -/
theorem pair_bends (hD : 0 < D) : HasDerivAt (fun z => e L z D) (-kzz L z D) z ∧ HasDerivAt (fun D => e L z D) (-kzD L z D) D ∧
    HasDerivAt (fun z => p₂ L z D) (-kzD L z D) z ∧ HasDerivAt (fun D => p₂ L z D) (-kDD L z D) D := by
  obtain ⟨r1, r2⟩ := ratio_way (L := L) (t := z) hD (hasDerivAt_id z) (hasDerivAt_const z D)
  obtain ⟨r3, r4⟩ := ratio_way (L := L) (t := D) hD (hasDerivAt_const D z) (hasDerivAt_id D)
  refine ⟨(r2.sub r1).congr_deriv ?_, (r4.sub r3).congr_deriv ?_, r2.congr_deriv ?_, r4.congr_deriv ?_⟩ <;> simp only [id, kzz, kzD, kDD, e] <;> ring

/-! ## The means -/

section Means

variable {u : ℝ → ℝ} (hu : ∀ w, HasDerivAt L.h' (-u w) w) (hc : Continuous u)
include hu

lemma continuous_slope : Continuous L.h' := continuous_iff_continuousAt.2 fun w => (hu w).continuousAt

lemma bend_nonneg (w : ℝ) : 0 ≤ u w := by
  have h1 : deriv L.h' w ≤ 0 := L.falls.antitone.deriv_nonpos
  rw [(hu w).deriv] at h1; linarith

/-- **Lemma 3 (a)** of offset_bounds.rst, `e = E s`. -/
theorem pair_mean_slope : e L z D = mean L L.h' z D := by
  have h1 : ∫ w in z..z + D, L.φ w * L.h' w = L.φ (z + D) - L.φ z :=
    intervalIntegral.integral_eq_sub_of_hasDerivAt (fun w _ => L.hasDeriv_φ w) ((L.continuous_φ.mul (continuous_slope hu)).intervalIntegrable _ _)
  rw [mean, h1, e, p₁, p₂, ← sub_div]

include hc

/-- **Lemma 3 (a)** of offset_bounds.rst, `k_zz = E u - V s`. -/
theorem pair_bend_mean : kzz L z D = mean L u z D - (mean L (fun w => L.h' w ^ 2) z D - mean L L.h' z D ^ 2) := by
  have cs := continuous_slope hu
  have d : ∀ w, HasDerivAt (fun w => L.φ w * L.h' w) (L.φ w * L.h' w ^ 2 - L.φ w * u w) w := fun w =>
    ((L.hasDeriv_φ w).mul (hu w)).congr_deriv (by ring)
  have i1 : IntervalIntegrable (fun w => L.φ w * L.h' w ^ 2) volume z (z + D) := (L.continuous_φ.mul (cs.pow 2)).intervalIntegrable _ _
  have i2 : IntervalIntegrable (fun w => L.φ w * u w) volume z (z + D) := (L.continuous_φ.mul hc).intervalIntegrable _ _
  have h1 := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := z) (b := z + D) (fun w _ => d w) (i1.sub i2)
  rw [intervalIntegral.integral_sub i1 i2] at h1
  rw [← pair_mean_slope hu]
  have h2 : mean L (fun w => L.h' w ^ 2) z D - mean L u z D = p₂ L z D * L.h' (z + D) - p₁ L z D * L.h' z := by
    rw [mean, mean, ← sub_div, h1, p₁, p₂]; ring
  rw [show ∀ a b c : ℝ, a - (b - c) = c - (b - a) by intros; ring, h2, kzz, e]; ring

/-- The mean is of a chance. -/
lemma mean_const (hD : 0 < D) (c : ℝ) : mean L (fun _ => c) z D = c := by
  have h1 : ∫ w in z..z + D, L.φ w * c = P L z D * c := by
    rw [intervalIntegral.integral_mul_const, intervalIntegral.integral_eq_sub_of_hasDerivAt (fun w _ => L.hasDeriv_F w) (L.continuous_φ.intervalIntegrable _ _)]
    rfl
  rw [mean, h1, mul_div_cancel_left₀ _ (P_pos hD).ne']

omit hu hc in
lemma mean_le (hD : 0 < D) {f g : ℝ → ℝ} (hf : Continuous f) (hg : Continuous g) (h : ∀ w ∈ Icc z (z + D), f w ≤ g w) : mean L f z D ≤ mean L g z D := by
  refine div_le_div_of_nonneg_right ?_ (P_pos hD).le
  exact intervalIntegral.integral_mono_on (by linarith) ((L.continuous_φ.mul hf).intervalIntegrable _ _) ((L.continuous_φ.mul hg).intervalIntegrable _ _)
    fun w hw => mul_le_mul_of_nonneg_left (h w hw) (L.φ_pos w).le

omit hu hc in
lemma mean_linear {f g : ℝ → ℝ} (hf : Continuous f) (hg : Continuous g) (a b : ℝ) :
    mean L (fun w => a * f w + b * g w) z D = a * mean L f z D + b * mean L g z D := by
  have i1 : IntervalIntegrable (fun w => a * (L.φ w * f w)) volume z (z + D) := (continuous_const.mul (L.continuous_φ.mul hf)).intervalIntegrable _ _
  have i2 : IntervalIntegrable (fun w => b * (L.φ w * g w)) volume z (z + D) := (continuous_const.mul (L.continuous_φ.mul hg)).intervalIntegrable _ _
  have h1 : ∫ w in z..z + D, L.φ w * (a * f w + b * g w) = a * (∫ w in z..z + D, L.φ w * f w) + b * ∫ w in z..z + D, L.φ w * g w := by
    rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_add i1 i2]
    exact intervalIntegral.integral_congr fun w _ => by ring
  rw [mean, h1]; simp only [mean]; ring

/-- **Lemma 3 (c)** of offset_bounds.rst: `0 ≤ s₁ - s₂ ≤ D max u`, and `min u - (s₁ - s₂)² / 4 ≤ k_zz ≤ max u`, over the ages between. -/
theorem pair_close (hD : 0 < D) {lo hi : ℝ} (hlo : ∀ w ∈ Icc z (z + D), lo ≤ u w) (hhi : ∀ w ∈ Icc z (z + D), u w ≤ hi) :
    0 ≤ L.h' z - L.h' (z + D) ∧ L.h' z - L.h' (z + D) ≤ D * hi ∧ lo - (L.h' z - L.h' (z + D)) ^ 2 / 4 ≤ kzz L z D ∧ kzz L z D ≤ hi := by
  have cs := continuous_slope hu
  have h12 := L.falls (show z < z + D by linarith)
  obtain ⟨b1, b2⟩ := pair_between (L := L) (z := z) hD
  refine ⟨by linarith, ?_, ?_, ?_⟩
  · obtain ⟨c, hc', e1⟩ := exists_hasDerivAt_eq_slope L.h' (fun w => -u w) (show z < z + D by linarith) cs.continuousOn fun w _ => hu w
    rw [add_sub_cancel_left, eq_div_iff hD.ne'] at e1
    have := mul_le_mul_of_nonneg_right (hhi c ⟨hc'.1.le, hc'.2.le⟩) hD.le
    linarith
  · -- the variance is at most `(e - s₂) (s₁ - e)`
    rw [pair_bend_mean hu hc]
    have h1 := mean_le (L := L) (z := z) hD (f := fun w => L.h' w ^ 2) (g := fun w => (L.h' z + L.h' (z + D)) * L.h' w + -(L.h' z * L.h' (z + D)) * 1)
      (cs.pow 2) (by fun_prop) fun w hw => by
        have a1 := L.falls.antitone hw.1
        have a2 := L.falls.antitone hw.2
        nlinarith [mul_nonneg (sub_nonneg.2 a1) (sub_nonneg.2 a2)]
    rw [mean_linear cs continuous_const, mean_const hu hc hD, ← pair_mean_slope hu] at h1
    have h2 := mean_le (L := L) (z := z) hD continuous_const hc hlo
    rw [mean_const hu hc hD] at h2
    rw [← pair_mean_slope hu]
    nlinarith [sq_nonneg (2 * e L z D - L.h' z - L.h' (z + D))]
  · rw [pair_bend_mean hu hc]
    have h1 := mean_le (L := L) (z := z) hD hc continuous_const hhi
    rw [mean_const hu hc hD] at h1
    have h2 := mean_le (L := L) (z := z) hD (f := fun w => 2 * mean L L.h' z D * L.h' w + -(mean L L.h' z D ^ 2) * 1) (g := fun w => L.h' w ^ 2)
      (by fun_prop) (cs.pow 2) fun w _ => by nlinarith [sq_nonneg (L.h' w - mean L L.h' z D)]
    rw [mean_linear cs continuous_const, mean_const hu hc hD] at h2
    nlinarith

end Means

/-! ## (b) Which way they go -/

/-- **Lemma 3 (b)** of offset_bounds.rst: as `z` rises with `D` fixed, `p₁` does not fall and `p₂` and `e` do not rise. -/
theorem pair_ways_z (hD : 0 < D) : Monotone (fun z => p₁ L z D) ∧ Antitone (fun z => p₂ L z D) ∧ Antitone fun z => e L z D := by
  have r1 : ∀ z, HasDerivAt (fun z => p₁ L z D) (p₁ L z D * (L.h' z - e L z D)) z := fun z =>
    (ratio_way (L := L) (t := z) hD (hasDerivAt_id z) (hasDerivAt_const z D)).1.congr_deriv (by simp)
  obtain b := fun z => pair_bends (L := L) (z := z) hD
  refine ⟨monotone_of_hasDerivAt_nonneg r1 fun z => ?_, antitone_of_hasDerivAt_nonpos (fun z => (b z).2.2.1) fun z => ?_,
    antitone_of_hasDerivAt_nonpos (fun z => (b z).1) fun z => ?_⟩
  · exact mul_nonneg (p₁_pos hD).le (sub_pos.2 (pair_between hD).2).le
  · exact neg_nonpos.2 (pair_bends_nonneg hD).2.1
  · exact neg_nonpos.2 (pair_bends_nonneg hD).1

/-- **Lemma 3 (b)** of offset_bounds.rst: as `D` rises with `z` fixed, none of the three rises. -/
theorem pair_ways_D : AntitoneOn (fun D => p₁ L z D) (Ioi 0) ∧ AntitoneOn (fun D => p₂ L z D) (Ioi 0) ∧ AntitoneOn (fun D => e L z D) (Ioi 0) := by
  have r1 : ∀ D, 0 < D → HasDerivAt (fun D => p₁ L z D) (-(p₁ L z D * p₂ L z D)) D := fun D hD =>
    (ratio_way (L := L) (t := D) hD (hasDerivAt_const D z) (hasDerivAt_id D)).1.congr_deriv (by simp)
  have down : ∀ {f f' : ℝ → ℝ}, (∀ D, 0 < D → HasDerivAt f (f' D) D) → (∀ D, 0 < D → f' D ≤ 0) → AntitoneOn f (Ioi 0) := fun hd hn =>
    antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ioi 0) (fun D hD => (hd D hD).continuousAt.continuousWithinAt)
      (fun D hD => (hd D (interior_subset hD)).hasDerivWithinAt) fun D hD => hn D (interior_subset hD)
  exact ⟨down r1 fun D hD => neg_nonpos.2 (mul_nonneg (p₁_pos hD).le (p₂_pos hD).le),
    down (fun D hD => (pair_bends (L := L) (z := z) hD).2.2.2) fun D hD => neg_nonpos.2 (pair_bends_nonneg hD).2.2,
    down (fun D hD => (pair_bends (L := L) (z := z) hD).2.1) fun D hD => neg_nonpos.2 (pair_bends_nonneg hD).2.1⟩

/-! ## What the page says of the distance and of `log P` -/

/-- After **Lemma 3** of offset_bounds.rst: with `w = g₀ + d` and `w' = g₀ + d'`, `g₀ = e ^ (-q)` the gap, `r = e ^ (-q) / w` and `r' = e ^ (-q) / w'`, the distance `log (w' / w)` has the first derivative
`r - r'` in `q`, and that has the derivative `-(r - r') (1 - r - r')`. -/
theorem pair_distance {d d' q : ℝ} (hd : 0 ≤ d) (hd' : 0 ≤ d') :
    HasDerivAt (fun q => log ((exp (-q) + d') / (exp (-q) + d))) (exp (-q) / (exp (-q) + d) - exp (-q) / (exp (-q) + d')) q ∧
      HasDerivAt (fun q => exp (-q) / (exp (-q) + d) - exp (-q) / (exp (-q) + d'))
        (-((exp (-q) / (exp (-q) + d) - exp (-q) / (exp (-q) + d')) * (1 - exp (-q) / (exp (-q) + d) - exp (-q) / (exp (-q) + d')))) q := by
  have hE := exp_pos (-q)
  have dE : HasDerivAt (fun q : ℝ => exp (-q)) (-exp (-q)) q := by simpa using (hasDerivAt_neg q).exp
  have w1 : 0 < exp (-q) + d := by linarith
  have w2 : 0 < exp (-q) + d' := by linarith
  constructor
  · refine (((dE.add_const d').fun_div (dE.add_const d) w1.ne').log (div_pos w2 w1).ne').congr_deriv ?_
    field_simp; ring
  · refine ((dE.div (dE.add_const d) w1.ne').sub (dE.div (dE.add_const d') w2.ne')).congr_deriv ?_
    field_simp; ring

/-- After **Lemma 3** of offset_bounds.rst: `log P` of a Weibull and of a LogLogistic. -/
theorem pair_log_forms (z : ℝ) {D : ℝ} (hD : 0 < D) :
    log ((1 - exp (-exp (z + D))) - (1 - exp (-exp z))) = -exp z + log (1 - exp (-(exp z * (exp D - 1)))) ∧
      log ((1 + exp (-(z + D)))⁻¹ - (1 + exp (-z))⁻¹) = log ((1 + exp (-(z + D)))⁻¹) + log (1 - (1 + exp (-z))⁻¹) + log (1 - exp (-D)) := by
  have h1 : 0 < exp D - 1 := by have := add_one_lt_exp hD.ne'; linarith
  have h2 : 0 < 1 - exp (-(exp z * (exp D - 1))) := sub_pos.2 (exp_lt_one_iff.2 (neg_neg_of_pos (mul_pos (exp_pos z) h1)))
  have h3 : 0 < 1 - exp (-D) := sub_pos.2 (exp_lt_one_iff.2 (by linarith))
  constructor
  · rw [show (1 - exp (-exp (z + D))) - (1 - exp (-exp z)) = exp (-exp z) * (1 - exp (-(exp z * (exp D - 1)))) by
      rw [mul_sub, mul_one, ← exp_add, exp_add z D]; ring_nf, log_mul (exp_pos _).ne' h2.ne', log_exp]
  · have a1 : 0 < 1 + exp (-(z + D)) := by positivity
    have a2 : 0 < 1 + exp (-z) := by positivity
    have a3 : 0 < 1 - (1 + exp (-z))⁻¹ := sub_pos.2 (inv_lt_one_of_one_lt₀ (by linarith [exp_pos (-z)]))
    rw [← log_mul (by positivity) a3.ne', ← log_mul (by positivity) h3.ne']
    congr 1
    have e1 : exp (-(z + D)) = exp (-z) * exp (-D) := by rw [← exp_add]; congr 1; ring
    rw [e1] at a1 ⊢
    field_simp; ring

#print axioms pair_slopes
#print axioms pair_bends
#print axioms pair_bends_nonneg
#print axioms pair_mean_slope
#print axioms pair_bend_mean
#print axioms pair_ways_z
#print axioms pair_ways_D
#print axioms pair_between
#print axioms pair_close
#print axioms pair_way
#print axioms pair_distance
#print axioms pair_log_forms

end Surpyval.OffsetBoundsPairs
