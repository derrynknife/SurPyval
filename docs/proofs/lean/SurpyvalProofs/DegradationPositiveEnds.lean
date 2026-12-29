import SurpyvalProofs.DegradationPositiveBest

/-!
# Destructive degradation with a Weibull or a LogLogistic response: open ends

Theorem 26 (d), (e) and (f) of `degradation_joint.rst`: with readings at the first or the last time that are all known only to
be at most a value, the best path may want to be 0 there. The comparison that decides, and the slope that often does.
-/

open Set Filter Topology Real

namespace Surpyval.DegradationPositiveEnds

open Surpyval.GeneralBest Surpyval.GeneralLogConcave Surpyval.DegradationBreaks Surpyval.DegradationBreaksBest
open Surpyval.DegradationPositive Surpyval.DegradationPositiveSide Surpyval.DegradationPositiveBest

variable {ι : Type*} [Fintype ι] {F g ψ : ℝ → ℝ} {φ y : ι → ℝ} {know : ι → Reading} {T m b : ℝ}

/-! ## (d) -/

omit [Fintype ι] in
/-- The path `m |φ - T|` lifted by `ε`. -/
lemma lifted (hT : OpenEnd φ know T) (hm : 0 < m) (hb : 0 < b) : ∃ θ : ℝ → ℝ × ℝ × ℝ,
    (∀ ε i, pathAt φ (θ ε) i = m * |φ i - T| + ε) ∧ (∀ ε, (θ ε).2.2 = b) ∧ ∀ ε, 0 < ε → θ ε ∈ Paths φ := by
  have mem : ∀ θ : ℝ → ℝ × ℝ × ℝ, (∀ ε i, pathAt φ (θ ε) i = m * |φ i - T| + ε) → (∀ ε, (θ ε).2.2 = b) →
      ∀ ε, 0 < ε → θ ε ∈ Paths φ := fun θ h1 h2 ε hε => ⟨fun i => by
        rw [h1]; have := mul_nonneg hm.le (abs_nonneg (φ i - T)); linarith, by rw [h2]; exact hb⟩
  rcases hT.2.1 with hs | hs
  · have h1 : ∀ ε i, pathAt φ (ε - m * T, m, b) i = m * |φ i - T| + ε := fun ε i => by
      rw [abs_of_nonneg (sub_nonneg.2 (hs i))]; simp only [pathAt]; ring
    exact ⟨fun ε => (ε - m * T, m, b), h1, fun _ => rfl, mem _ h1 fun _ => rfl⟩
  · have h1 : ∀ ε i, pathAt φ (ε + m * T, -m, b) i = m * |φ i - T| + ε := fun ε i => by
      rw [abs_of_nonpos (sub_nonpos.2 (hs i))]; simp only [pathAt]; ring
    exact ⟨fun ε => (ε + m * T, -m, b), h1, fun _ => rfl, mem _ h1 fun _ => rfl⟩

open Classical in
/-- The rows at `T`. -/
noncomputable def atEnd (φ : ι → ℝ) (T : ℝ) : Finset ι := Finset.univ.filter fun i => ¬φ i ≠ T

lemma mem_atEnd {i : ι} : i ∈ atEnd φ T ↔ φ i = T := by classical simp [atEnd]

/-- The likelihood in the rows at other times and those at `T`. -/
lemma posLik_split (θ : ℝ × ℝ × ℝ) (T : ℝ) : posLik F g φ y know θ
    = (∑ i ∈ others φ T, rowLik F g (y i) (pathAt φ θ i) θ.2.2 (know i))
      + ∑ i ∈ atEnd φ T, rowLik F g (y i) (pathAt φ θ i) θ.2.2 (know i) := by
  classical
  have h1 : others φ T = Finset.univ.filter fun i => φ i ≠ T := by ext i; simp [mem_others]
  have h2 : atEnd φ T = Finset.univ.filter fun i => ¬φ i ≠ T := by ext i; simp [mem_atEnd]
  rw [h1, h2]
  exact (Finset.sum_filter_add_sum_filter_not Finset.univ (fun i => φ i ≠ T) _).symm

/-- On the lifted path. -/
lemma posLik_lifted (hT : OpenEnd φ know T) {θ : ℝ → ℝ × ℝ × ℝ} (h1 : ∀ ε i, pathAt φ (θ ε) i = m * |φ i - T| + ε)
    (h2 : ∀ ε, (θ ε).2.2 = b) (ε : ℝ) : posLik F g φ y know (θ ε)
    = (∑ i ∈ others φ T, rowLik F g (y i) (m * |φ i - T| + ε) b (know i))
      + ∑ i ∈ atEnd φ T, log (F (b * log (y i / ε))) := by
  rw [posLik_split _ T]
  congr 1
  · exact Finset.sum_congr rfl fun i _ => by rw [h1, h2]
  · refine Finset.sum_congr rfl fun i hi => ?_
    have hi := mem_atEnd.1 hi
    rw [h1, h2, hi, sub_self, abs_zero, mul_zero, zero_add, hT.2.2 i hi]
    rfl

/-- As the lift goes to 0 the likelihood goes to that of the other rows. -/
lemma lifted_limit (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i) (hT : OpenEnd φ know T) (hm : 0 < m) (hb : 0 < b)
    {θ : ℝ → ℝ × ℝ × ℝ} (h1 : ∀ ε i, pathAt φ (θ ε) i = m * |φ i - T| + ε) (h2 : ∀ ε, (θ ε).2.2 = b) :
    Tendsto (fun ε => posLik F g φ y know (θ ε)) (𝓝[>] 0) (𝓝 (sideLik F g φ y know T m b)) := by
  have a1 : Tendsto (fun ε => ∑ i ∈ others φ T, rowLik F g (y i) (m * |φ i - T| + ε) b (know i)) (𝓝[>] 0)
      (𝓝 (sideLik F g φ y know T m b)) := by
    refine tendsto_finsetSum _ fun i hi => ?_
    refine rowLik_limit h (hy i) (mul_pos hm (far_pos (mem_others.1 hi))) hb (know i) ?_ tendsto_const_nhds
    have : Continuous fun ε : ℝ => m * |φ i - T| + ε := by fun_prop
    simpa using (this.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
  have a2 : Tendsto (fun ε => ∑ i ∈ atEnd φ T, log (F (b * log (y i / ε)))) (𝓝[>] 0) (𝓝 (∑ i ∈ atEnd φ T, 0)) := by
    refine tendsto_finsetSum _ fun i _ => ?_
    have c1 : Tendsto (fun ε : ℝ => y i / ε) (𝓝[>] 0) atTop := by
      simpa [div_eq_mul_inv] using (tendsto_inv_nhdsGT_zero (𝕜 := ℝ)).const_mul_atTop (hy i)
    have c2 := h.high.comp ((tendsto_log_atTop.comp c1).const_mul_atTop hb)
    have c3 := (continuousAt_log one_ne_zero).tendsto.comp c2
    rw [log_one] at c3
    exact c3
  have := a1.add a2
  rw [Finset.sum_const_zero, add_zero] at this
  exact this.congr fun ε => (posLik_lifted hT h1 h2 ε).symm

/-- A best answer is at least the likelihood on every path that is 0 at an open end. -/
lemma best_ge_side (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i) (hT : OpenEnd φ know T) (hm : 0 < m) (hb : 0 < b)
    {θ₀ : ℝ × ℝ × ℝ} (hθ₀ : Highest (posLik F g φ y know) (Paths φ) θ₀) :
    sideLik F g φ y know T m b ≤ posLik F g φ y know θ₀ := by
  obtain ⟨θ, h1, h2, h3⟩ := lifted hT hm hb
  exact le_of_tendsto (lifted_limit h hy hT hm hb h1 h2)
    (by filter_upwards [self_mem_nhdsWithin] with ε hε using hθ₀.2 _ (h3 ε hε))

/-- **Theorem 26 (d)** of degradation_joint.rst. If no closed path explains every row, and the path cannot turn freely about
the exact readings, there is a best answer if and only if some path and `b` have a log-likelihood of at least every `M_T`, `T` an open end. -/
theorem positive_best_iff (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hy : ∀ i, 0 < y i) (he : ∃ i, know i = .exact)
    (hna : ¬Explained φ y know) (hnb : ¬Turns φ know) :
    (∃ θ, Highest (posLik F g φ y know) (Paths φ) θ) ↔ ∃ θ ∈ Paths φ, ∀ T m b, OpenEnd φ know T →
      IsSideBest F g φ y know T m b → sideLik F g φ y know T m b ≤ posLik F g φ y know θ := by
  constructor
  · rintro ⟨θ, hθ⟩
    exact ⟨θ, hθ.1, fun T m b hT hb => best_ge_side h hy hT hb.1 hb.2.1 hθ⟩
  · rintro ⟨θ, hθ, hall⟩
    by_cases hbest : ∀ θ' ∈ Paths φ, posLik F g φ y know θ' ≤ posLik F g φ y know θ
    · exact ⟨θ, hθ, hbest⟩
    · push Not at hbest
      obtain ⟨θ₁, hθ₁, hlt⟩ := hbest
      refine highest_of_no_end h hy he hna hnb hθ₁ fun T m b hT hm hb => ?_
      obtain ⟨m', b', hM, -⟩ := positive_side_best h hs hy hT he hna
      exact ((hM.2.2 m b hm hb).trans (hall T m' b' hT hM)).trans_lt hlt

/-! ## (e) -/

/-- The slope of what a row adds in the log of its scale, -/
lemma rowLik_slope (h : LogConcaveLaw F g ψ) {y α b : ℝ} (hy : 0 < y) (hα : 0 < α) (hb : 0 < b) (k : Reading) :
    HasDerivAt (fun α => rowLik F g y α b k) (1 / α * -(b * partSlope F g ψ k (b * log (y / α)))) α := by
  have h1 : HasDerivAt (fun α : ℝ => b * (log y - log α)) (b * -(1 / α)) α := by
    simpa using (((hasDerivAt_log hα.ne').const_sub (log y)).const_mul b)
  have h2 := ((part_hasDerivAt h k (b * (log y - log α))).comp α h1).add_const (if k = .exact then log b - log y else 0)
  rw [← log_div hy.ne' hα.ne'] at h2
  refine (h2.congr_deriv (by ring)).congr_of_eventuallyEq ?_
  filter_upwards [lt_mem_nhds hα] with a ha
  rw [rowLik_eq h hy hb, log_div hy.ne' (ne_of_gt ha)]
  rfl

/-- `D_T`, the sum over the rows at other times of `1 / α i` times the slope of the row's part in `log α i`, at `α i = m |φ i - T|`:
the slope at which the likelihood of the other rows rises as the path is lifted. -/
noncomputable def endSlope (F g ψ : ℝ → ℝ) (φ y : ι → ℝ) (know : ι → Reading) (T m b : ℝ) : ℝ :=
  ∑ i ∈ others φ T, 1 / (m * |φ i - T|) * -(b * partSlope F g ψ (know i) (b * log (y i / (m * |φ i - T|))))

/-- `D_T` is that slope. -/
theorem endSlope_is (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i) (hm : 0 < m) (hb : 0 < b) :
    HasDerivAt (fun ε => ∑ i ∈ others φ T, rowLik F g (y i) (m * |φ i - T| + ε) b (know i))
      (endSlope F g ψ φ y know T m b) 0 := by
  refine HasDerivAt.fun_sum fun i hi => ?_
  have h1 := rowLik_slope h (hy i) (mul_pos hm (far_pos (mem_others.1 hi))) hb (know i)
  have h2 : HasDerivAt (fun ε : ℝ => m * |φ i - T| + ε) 1 0 := by simpa using (hasDerivAt_id' (0 : ℝ)).const_add (m * |φ i - T|)
  have h1' : HasDerivAt (fun α => rowLik F g (y i) α b (know i))
      (1 / (m * |φ i - T|) * -(b * partSlope F g ψ (know i) (b * log (y i / (m * |φ i - T|))))) (m * |φ i - T| + 0) := by
    rwa [add_zero]
  exact (h1'.comp (0 : ℝ) h2).congr_deriv (mul_one _)

/-- Where the slope `D_T` is above what the rows at `T` lose, some lift does better than `M_T`. -/
lemma lift_gains (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i) (hT : OpenEnd φ know T) (hm : 0 < m) (hb : 0 < b) {r : ι → ℝ}
    (hr : ∀ i ∈ atEnd φ T, Tendsto (fun ε => log (F (b * log (y i / ε))) / ε) (𝓝[>] 0) (𝓝 (-r i)))
    (hD : ∑ i ∈ atEnd φ T, r i < endSlope F g ψ φ y know T m b) :
    ∃ θ ∈ Paths φ, sideLik F g φ y know T m b < posLik F g φ y know θ := by
  obtain ⟨θ, h1, h2, h3⟩ := lifted hT hm hb
  have a1 := (hasDerivAt_iff_tendsto_slope_zero.1 (endSlope_is (φ := φ) (know := know) (T := T) h hy hm hb)).mono_left
    (nhdsGT_le_nhdsNE 0)
  have a2 : Tendsto (fun ε => ∑ i ∈ atEnd φ T, log (F (b * log (y i / ε))) / ε) (𝓝[>] 0) (𝓝 (∑ i ∈ atEnd φ T, -r i)) :=
    tendsto_finsetSum _ hr
  have a3 := a1.add a2
  rw [Finset.sum_neg_distrib] at a3
  obtain ⟨ε, hε, hε0⟩ := ((a3.eventually (lt_mem_nhds (by linarith : 0 < endSlope F g ψ φ y know T m b
    + -∑ i ∈ atEnd φ T, r i))).and self_mem_nhdsWithin).exists
  have hε0 : 0 < ε := hε0
  refine ⟨θ ε, h3 ε hε0, ?_⟩
  rw [posLik_lifted hT h1 h2]
  have e0 : ∑ i ∈ others φ T, rowLik F g (y i) (m * |φ i - T| + 0) b (know i) = sideLik F g φ y know T m b := by
    simp only [add_zero]; rfl
  simp only [zero_add, smul_eq_mul] at hε
  rw [e0, ← Finset.sum_div, inv_mul_eq_div, ← add_div] at hε
  have := (div_pos_iff_of_pos_right hε0).1 hε
  linarith

/-- A lift that does better than the greatest `M_T` gives a best answer. -/
lemma best_of_gain (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hy : ∀ i, 0 < y i) (he : ∃ i, know i = .exact)
    (hna : ¬Explained φ y know) (hnb : ¬Turns φ know)
    (hmax : ∀ T' m' b', OpenEnd φ know T' → IsSideBest F g φ y know T' m' b' →
      sideLik F g φ y know T' m' b' ≤ sideLik F g φ y know T m b)
    (hg : ∃ θ ∈ Paths φ, sideLik F g φ y know T m b < posLik F g φ y know θ) :
    ∃ θ, Highest (posLik F g φ y know) (Paths φ) θ := by
  obtain ⟨θ, hθ, hlt⟩ := hg
  exact (positive_best_iff h hs hy he hna hnb).2 ⟨θ, hθ, fun T' m' b' hT' hb' => (hmax T' m' b' hT' hb').trans hlt.le⟩

/-- `F` of the smallest extreme value, the law of `W` for a Weibull response. -/
noncomputable abbrev sevF : ℝ → ℝ := fun z => 1 - exp (-exp z)
/-- Its density. -/
noncomputable abbrev sevG : ℝ → ℝ := fun z => exp (z - exp z)
/-- The slope of the log of that. -/
noncomputable abbrev sevS : ℝ → ℝ := fun z => 1 - exp z

/-- `F` of the Logistic, the law of `W` for a LogLogistic response. -/
noncomputable abbrev logiF : ℝ → ℝ := fun z => (1 + exp (-z))⁻¹
/-- Its density. -/
noncomputable abbrev logiG : ℝ → ℝ := fun z => (1 + exp (-z))⁻¹ * (1 - (1 + exp (-z))⁻¹)
/-- The slope of the log of that. -/
noncomputable abbrev logiS : ℝ → ℝ := fun z => 1 - 2 * (1 + exp (-z))⁻¹

/-- A Weibull row at `T` loses less than any part of the lift. -/
lemma sev_loss {y b : ℝ} (hy : 0 < y) (hb : 0 < b) :
    Tendsto (fun ε => log (sevF (b * log (y / ε))) / ε) (𝓝[>] 0) (𝓝 0) := by
  have c1 : Tendsto (fun ε : ℝ => y / ε) (𝓝[>] 0) atTop := by
    simpa [div_eq_mul_inv] using (tendsto_inv_nhdsGT_zero (𝕜 := ℝ)).const_mul_atTop hy
  have c2 : Tendsto (fun ε : ℝ => (y / ε) ^ b) (𝓝[>] 0) atTop := (tendsto_rpow_atTop hb).comp c1
  have c3 : Tendsto (fun s : ℝ => s ^ (1 / b) * exp (-1 * s)) atTop (𝓝 0) :=
    tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero _ _ one_pos
  have c4 := ((c3.comp c2).const_mul (2 / y))
  rw [mul_zero] at c4
  have c5 := (tendsto_exp_neg_atTop_nhds_zero.comp c2).eventually (ge_mem_nhds (show (0 : ℝ) < 1 / 2 by norm_num))
  refine squeeze_zero_norm' ?_ c4
  filter_upwards [self_mem_nhdsWithin, c5] with ε hε h5
  have hε : 0 < ε := hε
  have hv : 0 < y / ε := div_pos hy hε
  have h5 : exp (-(y / ε) ^ b) ≤ 1 / 2 := h5
  have e1 : exp (b * log (y / ε)) = (y / ε) ^ b := by rw [rpow_def_of_pos hv]; ring_nf
  simp only [sevF, Function.comp]
  rw [e1]
  set x := exp (-(y / ε) ^ b) with hx
  have hx0 : 0 < x := exp_pos _
  have h6 : -(2 * x) ≤ log (1 - x) := by
    have h7 := one_sub_inv_le_log_of_pos (show 0 < 1 - x by linarith)
    refine le_trans ?_ h7
    have : 1 - (1 - x)⁻¹ = -(x / (1 - x)) := by have : 1 - x ≠ 0 := by linarith
                                                field_simp; ring
    rw [this, neg_le_neg_iff, div_le_iff₀ (by linarith)]
    nlinarith
  have h7 : log (1 - x) ≤ 0 := log_nonpos (by linarith) (by linarith)
  have e2 : ((y / ε) ^ b) ^ (1 / b) = y / ε := by rw [← rpow_mul hv.le, mul_one_div_cancel hb.ne', rpow_one]
  rw [norm_div, norm_of_nonpos h7, norm_of_nonneg hε.le, e2, neg_one_mul, ← hx, div_le_iff₀ hε]
  have : 2 / y * (y / ε * x) * ε = 2 * x := by field_simp
  rw [this]; linarith

/-- **Theorem 26 (e), a Weibull response** of degradation_joint.rst. In (d) let `T` be an open end with the greatest `M_T`. If
`D_T > 0` there is a best answer, -/
theorem positive_weibull_if_rises (hy : ∀ i, 0 < y i) (he : ∃ i, know i = .exact) (hna : ¬Explained φ y know)
    (hnb : ¬Turns φ know) (hT : OpenEnd φ know T) (hbest : IsSideBest sevF sevG φ y know T m b)
    (hmax : ∀ T' m' b', OpenEnd φ know T' → IsSideBest sevF sevG φ y know T' m' b' →
      sideLik sevF sevG φ y know T' m' b' ≤ sideLik sevF sevG φ y know T m b)
    (hD : 0 < endSlope sevF sevG sevS φ y know T m b) : ∃ θ, Highest (posLik sevF sevG φ y know) (Paths φ) θ := by
  refine best_of_gain sev_law sev_slope_falls hy he hna hnb hmax ?_
  refine lift_gains sev_law hy hT hbest.1 hbest.2.1 (r := fun _ => 0) (fun i _ => ?_) (by simpa using hD)
  rw [neg_zero]; exact sev_loss (hy i) hbest.2.1

lemma logi_falls : StrictAnti logiS := breaks_responses.2.2.1.2

lemma logi_value {y ε b : ℝ} (hy : 0 < y) (hε : 0 < ε) : log (logiF (b * log (y / ε))) = -log (1 + (ε / y) ^ b) := by
  have e : exp (-(b * log (y / ε))) = (ε / y) ^ b := by
    rw [rpow_def_of_pos (div_pos hε hy), log_div hy.ne' hε.ne', log_div hε.ne' hy.ne']; ring_nf
  simp only [logiF]
  rw [e, log_inv]

/-- **Theorem 26 (e), a LogLogistic response** of degradation_joint.rst. and for a LogLogistic one if `b > 1` there. -/
theorem positive_loglogistic_if_rises (hy : ∀ i, 0 < y i) (he : ∃ i, know i = .exact) (hna : ¬Explained φ y know)
    (hnb : ¬Turns φ know) (hT : OpenEnd φ know T) (hbest : IsSideBest logiF logiG φ y know T m b)
    (hmax : ∀ T' m' b', OpenEnd φ know T' → IsSideBest logiF logiG φ y know T' m' b' →
      sideLik logiF logiG φ y know T' m' b' ≤ sideLik logiF logiG φ y know T m b)
    (hb1 : 1 < b) (hD : 0 < endSlope logiF logiG logiS φ y know T m b) :
    ∃ θ, Highest (posLik logiF logiG φ y know) (Paths φ) θ := by
  refine best_of_gain logistic_law logi_falls hy he hna hnb hmax ?_
  refine lift_gains logistic_law hy hT hbest.1 hbest.2.1 (r := fun _ => 0) (fun i _ => ?_) (by simpa using hD)
  rw [neg_zero]
  have c1 : Tendsto (fun ε : ℝ => ε ^ (b - 1) / y i ^ b) (𝓝[>] 0) (𝓝 0) := by
    have : Tendsto (fun ε : ℝ => ε ^ (b - 1)) (𝓝[>] 0) (𝓝 0) := by
      have h1 : ContinuousAt (fun ε : ℝ => ε ^ (b - 1)) 0 := continuousAt_rpow_const _ _ (Or.inr (by linarith))
      have h2 := h1.tendsto
      simp only [zero_rpow (by linarith : b - 1 ≠ 0)] at h2
      exact h2.mono_left nhdsWithin_le_nhds
    simpa using this.div_const (y i ^ b)
  refine squeeze_zero_norm' ?_ c1
  filter_upwards [self_mem_nhdsWithin] with ε hε
  have hε : 0 < ε := hε
  rw [logi_value (hy i) hε]
  have hx : 0 < (ε / y i) ^ b := rpow_pos_of_pos (div_pos hε (hy i)) _
  have h1 : 0 ≤ log (1 + (ε / y i) ^ b) := log_nonneg (by linarith)
  have h2 : log (1 + (ε / y i) ^ b) ≤ (ε / y i) ^ b := by linarith [log_le_sub_one_of_pos (show 0 < 1 + (ε / y i) ^ b by linarith)]
  rw [norm_div, norm_neg, norm_of_nonneg h1, norm_of_nonneg hε.le, div_le_iff₀ hε]
  refine h2.trans (le_of_eq ?_)
  rw [div_rpow hε.le (hy i).le, rpow_sub_one hε.ne']
  field_simp

/-- **Theorem 26 (e), a LogLogistic response with `b = 1`** of degradation_joint.rst. Then there is one if `D_T` is above the
sum of `1 / y` over the readings at `T`. -/
theorem positive_loglogistic_at_one (hy : ∀ i, 0 < y i) (he : ∃ i, know i = .exact) (hna : ¬Explained φ y know)
    (hnb : ¬Turns φ know) (hT : OpenEnd φ know T) (hbest : IsSideBest logiF logiG φ y know T m 1)
    (hmax : ∀ T' m' b', OpenEnd φ know T' → IsSideBest logiF logiG φ y know T' m' b' →
      sideLik logiF logiG φ y know T' m' b' ≤ sideLik logiF logiG φ y know T m 1)
    (hD : ∑ i ∈ atEnd φ T, 1 / y i < endSlope logiF logiG logiS φ y know T m 1) :
    ∃ θ, Highest (posLik logiF logiG φ y know) (Paths φ) θ := by
  refine best_of_gain logistic_law logi_falls hy he hna hnb hmax ?_
  refine lift_gains logistic_law hy hT hbest.1 one_pos (r := fun i => 1 / y i) (fun i _ => ?_) hD
  have h1 : HasDerivAt (fun ε : ℝ => -log (1 + ε / y i)) (-(1 / y i)) 0 := by
    have h2 : HasDerivAt (fun ε : ℝ => 1 + ε / y i) (1 / y i) 0 := by
      simpa using ((hasDerivAt_id' (0 : ℝ)).div_const (y i)).const_add 1
    have := (h2.log (by simp)).fun_neg
    simpa using this
  have h3 := (hasDerivAt_iff_tendsto_slope_zero.1 h1).mono_left (nhdsGT_le_nhdsNE 0)
  refine h3.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with ε hε
  rw [logi_value (hy i) hε, rpow_one]
  simp [div_eq_inv_mul]

/-! ## Three times -/

/-- At the best path that is 0 at `T` the slopes in the scale and in the shape are 0. -/
lemma side_flat (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i) (hbest : IsSideBest F g φ y know T m b) :
    (∑ i ∈ others φ T, partSlope F g ψ (know i) (b * log (y i / (m * |φ i - T|))) = 0) ∧
      ∑ i ∈ others φ T, (partSlope F g ψ (know i) (b * log (y i / (m * |φ i - T|))) * log (y i / |φ i - T|)
        + if know i = .exact then 1 / b else 0) = 0 := by
  have hm := hbest.1
  have hb := hbest.2.1
  have hH := (sideBest_iff h hy hm hb).1 hbest
  have hW : ∀ i ∈ others φ T, -(b * log m) + b * log (y i / |φ i - T|) = b * log (y i / (m * |φ i - T|)) := by
    intro i hi
    have hd := far_pos (mem_others.1 hi)
    rw [log_div (hy i).ne' hd.ne', log_div (hy i).ne' (mul_pos hm hd).ne', log_mul hm.ne' hd.ne']; ring
  have nb : ∀ᶠ v in 𝓝 (-(b * log m), b), 0 < v.2 := (continuous_snd.tendsto (-(b * log m), b)).eventually (lt_mem_nhds hb)
  have hloc : IsLocalMax (sideLine F g φ y know T) (-(b * log m), b) := by
    filter_upwards [nb] with v hv using hH.2 v hv
  constructor
  · have h1 : HasDerivAt (fun p : ℝ => sideLine F g φ y know T (p, b))
        (∑ i ∈ others φ T, partSlope F g ψ (know i) (-(b * log m) + b * log (y i / |φ i - T|))) (-(b * log m)) := by
      unfold sideLine
      refine HasDerivAt.fun_sum fun i _ => ?_
      have h2 : HasDerivAt (fun p : ℝ => p + b * log (y i / |φ i - T|)) 1 (-(b * log m)) := (hasDerivAt_id' _).add_const _
      simpa using ((part_hasDerivAt h (know i) _).comp (-(b * log m)) h2).add_const
        (if know i = .exact then log b - log (y i) else 0)
    have h3 : IsLocalMax (fun p : ℝ => sideLine F g φ y know T (p, b)) (-(b * log m)) := by
      have hc : ContinuousAt (fun p : ℝ => (p, b)) (-(b * log m)) := by fun_prop
      exact hc.eventually hloc
    have h4 := h3.hasDerivAt_eq_zero h1
    rwa [Finset.sum_congr rfl fun i hi => by rw [hW i hi]] at h4
  · have h1 : HasDerivAt (fun x : ℝ => sideLine F g φ y know T (-(b * log m), x))
        (∑ i ∈ others φ T, (partSlope F g ψ (know i) (-(b * log m) + b * log (y i / |φ i - T|)) * log (y i / |φ i - T|)
          + if know i = .exact then 1 / b else 0)) b := by
      unfold sideLine
      refine HasDerivAt.fun_sum fun i _ => ?_
      have h2 : HasDerivAt (fun x : ℝ => -(b * log m) + x * log (y i / |φ i - T|)) (log (y i / |φ i - T|)) b := by
        simpa using ((hasDerivAt_id' b).mul_const (log (y i / |φ i - T|))).const_add (-(b * log m))
      have h3 : HasDerivAt (fun x : ℝ => if know i = .exact then log x - log (y i) else 0)
          (if know i = .exact then 1 / b else 0) b := by
        split_ifs
        · simpa using (hasDerivAt_log hb.ne').sub_const (log (y i))
        · exact hasDerivAt_const _ _
      exact ((part_hasDerivAt h (know i) _).comp b h2).fun_add h3
    have h3 : IsLocalMax (fun x : ℝ => sideLine F g φ y know T (-(b * log m), x)) b := by
      have hc : ContinuousAt (fun x : ℝ => (-(b * log m), x)) b := by fun_prop
      exact hc.eventually hloc
    have h4 := h3.hasDerivAt_eq_zero h1
    rwa [Finset.sum_congr rfl fun i hi => by rw [hW i hi]] at h4

/-- The sum of the slopes of the rows at the time `S`. -/
noncomputable def slopesAt (F g ψ : ℝ → ℝ) (φ y : ι → ℝ) (know : ι → Reading) (T m b S : ℝ) : ℝ :=
  ∑ i, if φ i = S then partSlope F g ψ (know i) (b * log (y i / (m * |φ i - T|))) else 0

/-- With two other times a sum over the other rows is one over each. -/
lemma two_others {S R : ℝ} (hSR : S ≠ R) (hS : S ≠ T) (hR : R ≠ T) (h3 : ∀ i, φ i = T ∨ φ i = S ∨ φ i = R) (f : ι → ℝ) (c : ℝ → ℝ) :
    ∑ i ∈ others φ T, c (φ i) * f i = c S * (∑ i, if φ i = S then f i else 0) + c R * ∑ i, if φ i = R then f i else 0 := by
  classical
  have h1 : others φ T = Finset.univ.filter fun i => φ i ≠ T := by ext i; simp [mem_others]
  rw [h1, Finset.sum_filter, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rcases h3 i with h | h | h
  · simp [h, hS.symm, hR.symm]
  · simp [h, hS, hSR]
  · simp [h, hR, hSR.symm]

/-- `D_T` with three times in all: the slopes at the nearer time `S` and at the further one `R` cancel. -/
lemma endSlope_three (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i) (hbest : IsSideBest F g φ y know T m b) {S R : ℝ}
    (hS : S ≠ T) (hR : R ≠ T) (hSR : S ≠ R) (h3 : ∀ i, φ i = T ∨ φ i = S ∨ φ i = R) :
    slopesAt F g ψ φ y know T m b S = -slopesAt F g ψ φ y know T m b R ∧
      endSlope F g ψ φ y know T m b = b * slopesAt F g ψ φ y know T m b R * (1 / (m * |S - T|) - 1 / (m * |R - T|)) := by
  have h1 := (side_flat h hy hbest).1
  have h2 := two_others hSR hS hR h3 (fun i => partSlope F g ψ (know i) (b * log (y i / (m * |φ i - T|)))) fun _ => 1
  simp only [one_mul] at h2
  rw [h1] at h2
  have e1 : slopesAt F g ψ φ y know T m b S = -slopesAt F g ψ φ y know T m b R := by unfold slopesAt; linarith
  refine ⟨e1, ?_⟩
  have h4 := two_others hSR hS hR h3 (fun i => partSlope F g ψ (know i) (b * log (y i / (m * |φ i - T|))))
    fun x => -(b / (m * |x - T|))
  have h5 : endSlope F g ψ φ y know T m b = ∑ i ∈ others φ T, -(b / (m * |φ i - T|))
      * partSlope F g ψ (know i) (b * log (y i / (m * |φ i - T|))) := by
    unfold endSlope; exact Finset.sum_congr rfl fun i _ => by ring
  rw [h5, h4]
  have e2 : (∑ i, if φ i = S then partSlope F g ψ (know i) (b * log (y i / (m * |φ i - T|))) else 0)
      = -slopesAt F g ψ φ y know T m b R := e1
  rw [e2]
  unfold slopesAt
  ring

/-- **Theorem 26 (e), three times** of degradation_joint.rst. With three times in all, `T`, `S` between and `R`, and both ends open,
`D_T > 0`. -/
theorem positive_three_both_open {R' : ℝ} (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i) (hR : OpenEnd φ know R')
    (hbest : IsSideBest F g φ y know T m b) {S : ℝ} (hbetween : (T < S ∧ S < R') ∨ (R' < S ∧ S < T))
    (h3 : ∀ i, φ i = T ∨ φ i = S ∨ φ i = R') : 0 < endSlope F g ψ φ y know T m b := by
  have hS : S ≠ T := by rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩ <;> intro h <;> linarith
  have hRT : R' ≠ T := by rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩ <;> intro h <;> linarith
  have hSR : S ≠ R' := by rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩ <;> intro h <;> linarith
  rw [(endSlope_three h hy hbest hS hRT hSR h3).2]
  have hdS : 0 < |S - T| := abs_pos.2 (sub_ne_zero.2 hS)
  have hlt : |S - T| < |R' - T| := by
    rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩
    · rw [abs_of_pos (by linarith), abs_of_pos (by linarith)]; linarith
    · rw [abs_of_neg (by linarith), abs_of_neg (by linarith)]; linarith
  have hm := hbest.1
  have h4 : 0 < slopesAt F g ψ φ y know T m b R' := by
    obtain ⟨e, he⟩ := hR.1
    refine Finset.sum_pos' (fun i _ => ?_) ⟨e, Finset.mem_univ e, ?_⟩
    · split_ifs with hi
      · rw [hR.2.2 i hi]; exact (div_pos (h.pos _) (h.F_pos _)).le
      · exact le_rfl
    · rw [ite_eq_left he, hR.2.2 e he]; exact div_pos (h.pos _) (h.F_pos _)
  refine mul_pos (mul_pos hbest.2.1 h4) (sub_pos.2 ?_)
  exact one_div_lt_one_div_of_lt (mul_pos hm hdS) (mul_lt_mul_of_pos_left hlt hm)

/-- With three times in all the likelihood of the other rows on any line that is above 0 at them lies below a plane that touches it
at the best path that is 0 at `T`. -/
lemma side_tangent (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hy : ∀ i, 0 < y i)
    (hbest : IsSideBest F g φ y know T m b) {S R : ℝ} (hS : S ≠ T) (hR : R ≠ T) (hSR : S ≠ R)
    (h3 : ∀ i, φ i = T ∨ φ i = S ∨ φ i = R) {θ : ℝ × ℝ × ℝ} (hpaths : ∀ i ∈ others φ T, 0 < pathAt φ θ i) (hb' : 0 < θ.2.2) :
    ∑ i ∈ others φ T, rowLik F g (y i) (pathAt φ θ i) θ.2.2 (know i) ≤ sideLik F g φ y know T m b
      + θ.2.2 * (slopesAt F g ψ φ y know T m b R * ((log |R - T| - log (θ.1 + θ.2.1 * R)) - (log |S - T| - log (θ.1 + θ.2.1 * S)))) := by
  have hm := hbest.1
  have hb := hbest.2.1
  obtain ⟨e1, e2⟩ := endSlope_three h hy hbest hS hR hSR h3
  set b' := θ.2.2 with hb'def
  let α : ℝ → ℝ := fun x => θ.1 + θ.2.1 * x
  have hα : ∀ i, pathAt φ θ i = α (φ i) := fun i => rfl
  let c : ℝ → ℝ := fun x => log |x - T| - log (α x)
  -- each row lies below its tangent
  have hrow : ∀ i ∈ others φ T, rowLik F g (y i) (pathAt φ θ i) b' (know i) ≤ rowLik F g (y i) (m * |φ i - T|) b (know i)
      + ((b' - b) * (partSlope F g ψ (know i) (b * log (y i / (m * |φ i - T|))) * log (y i / |φ i - T|)
          + if know i = .exact then 1 / b else 0)
        + (b' * c (φ i) + b * log m) * partSlope F g ψ (know i) (b * log (y i / (m * |φ i - T|)))) := by
    intro i hi
    have hd := far_pos (mem_others.1 hi)
    rw [rowLik_eq h (hy i) hb', rowLik_eq h (hy i) hb]
    have t1 := below_line (part_concave h hs (know i)).concaveOn (part_hasDerivAt h (know i) (b * log (y i / (m * |φ i - T|))))
      (b' * log (y i / pathAt φ θ i))
    have t2 := log_le_sub_one_of_pos (div_pos hb' hb)
    rw [log_div hb'.ne' hb.ne'] at t2
    have ed : b' * log (y i / pathAt φ θ i) - b * log (y i / (m * |φ i - T|))
        = (b' - b) * log (y i / |φ i - T|) + (b' * c (φ i) + b * log m) := by
      rw [hα, log_div (hy i).ne' (by rw [← hα]; exact (hpaths i hi).ne'), log_div (hy i).ne' (mul_pos hm hd).ne',
        log_mul hm.ne' hd.ne', log_div (hy i).ne' hd.ne']
      simp only [c]; ring
    rw [ed] at t1
    have e3 : b' / b - 1 = (b' - b) * (1 / b) := by field_simp
    rw [e3] at t2
    split_ifs <;> nlinarith
  have hsum := Finset.sum_le_sum hrow
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, (side_flat h hy hbest).2, mul_zero, zero_add,
    two_others hSR hS hR h3 (fun i => partSlope F g ψ (know i) (b * log (y i / (m * |φ i - T|)))) fun x => b' * c x + b * log m]
    at hsum
  have eS : (∑ i, if φ i = S then partSlope F g ψ (know i) (b * log (y i / (m * |φ i - T|))) else 0)
      = -slopesAt F g ψ φ y know T m b R := e1
  have eR : (∑ i, if φ i = R then partSlope F g ψ (know i) (b * log (y i / (m * |φ i - T|))) else 0)
      = slopesAt F g ψ φ y know T m b R := rfl
  rw [eS, eR] at hsum
  have hside : ∑ i ∈ others φ T, rowLik F g (y i) (m * |φ i - T|) b (know i) = sideLik F g φ y know T m b := rfl
  rw [hside] at hsum
  refine hsum.trans (le_of_eq ?_)
  simp only [c, α]
  ring

/-- **Theorem 26 (f)** of degradation_joint.rst. With three times in all there is no best answer if `D_T ≤ 0` at an open end `T`.
`S` is the nearer of the other two. -/
theorem positive_three_none (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hy : ∀ i, 0 < y i) (hT : OpenEnd φ know T)
    (hbest : IsSideBest F g φ y know T m b) {S R : ℝ} (hbetween : (T < S ∧ S < R) ∨ (R < S ∧ S < T))
    (h3 : ∀ i, φ i = T ∨ φ i = S ∨ φ i = R) (hD : endSlope F g ψ φ y know T m b ≤ 0) :
    ¬∃ θ, Highest (posLik F g φ y know) (Paths φ) θ := by
  rintro ⟨θ, hθ⟩
  have hge := best_ge_side h hy hT hbest.1 hbest.2.1 hθ
  have hm := hbest.1
  have hb := hbest.2.1
  have hS : S ≠ T := by rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩ <;> intro h <;> linarith
  have hR : R ≠ T := by rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩ <;> intro h <;> linarith
  have hSR : S ≠ R := by rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩ <;> intro h <;> linarith
  have hdS : 0 < |S - T| := abs_pos.2 (sub_ne_zero.2 hS)
  have hdR : 0 < |R - T| := abs_pos.2 (sub_ne_zero.2 hR)
  have hlt : |S - T| < |R - T| := by
    rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩
    · rw [abs_of_pos (by linarith), abs_of_pos (by linarith)]; linarith
    · rw [abs_of_neg (by linarith), abs_of_neg (by linarith)]; linarith
  obtain ⟨e1, e2⟩ := endSlope_three h hy hbest hS hR hSR h3
  have hG : slopesAt F g ψ φ y know T m b R ≤ 0 := by
    by_contra hcon
    have h4 : 0 < 1 / (m * |S - T|) - 1 / (m * |R - T|) :=
      sub_pos.2 (one_div_lt_one_div_of_lt (mul_pos hm hdS) (mul_lt_mul_of_pos_left hlt hm))
    have := mul_pos (mul_pos hb (not_le.1 hcon)) h4
    rw [← e2] at this; linarith
  obtain ⟨hpaths, hb'⟩ := hθ.1
  set b' := θ.2.2 with hb'def
  -- the path at the other times, from its value at `T`
  obtain ⟨e, he⟩ := id hT.1
  have hαT := hpaths e
  let α : ℝ → ℝ := fun x => θ.1 + θ.2.1 * x
  have hα : ∀ i, pathAt φ θ i = α (φ i) := fun i => rfl
  -- `log (|x - T| / α x)` at the two other times
  let c : ℝ → ℝ := fun x => log |x - T| - log (α x)
  have hc : ∀ i, φ i = S → ∀ j, φ j = R → c S ≤ c R := by
    intro i hi j hj
    have h5 : 0 < α S := by rw [← hi, ← hα]; exact hpaths i
    have h6 : 0 < α R := by rw [← hj, ← hα]; exact hpaths j
    have h7 : 0 < α T := by rw [← he, ← hα]; exact hαT
    have h8 : |S - T| * α R ≤ |R - T| * α S := by
      simp only [α] at h5 h6 h7 ⊢
      rcases hbetween with ⟨a, b⟩ | ⟨a, b⟩
      · rw [abs_of_pos (by linarith), abs_of_pos (by linarith)]; nlinarith
      · rw [abs_of_neg (by linarith), abs_of_neg (by linarith)]; nlinarith
    have h9 := log_le_log (mul_pos hdS h6) h8
    rw [log_mul hdS.ne' h6.ne', log_mul hdR.ne' h5.ne'] at h9
    simp only [c]; linarith
  have hsum := side_tangent h hs hy hbest hS hR hSR h3 (θ := θ) (fun i _ => hpaths i) hb'
  -- where one of the two times has no row its sum is 0
  have hprod : slopesAt F g ψ φ y know T m b R * (c R - c S) ≤ 0 := by
    by_cases hex : (∃ i, φ i = S) ∧ ∃ j, φ j = R
    · obtain ⟨⟨i, hi⟩, j, hj⟩ := hex
      exact mul_nonpos_of_nonpos_of_nonneg hG (sub_nonneg.2 (hc i hi j hj))
    · have h0 : slopesAt F g ψ φ y know T m b R = 0 := by
        rw [not_and_or] at hex
        rcases hex with hx | hx
        · have : slopesAt F g ψ φ y know T m b S = 0 := Finset.sum_eq_zero fun i _ => ite_eq_right fun hi => hx ⟨i, hi⟩
          linarith
        · exact Finset.sum_eq_zero fun i _ => ite_eq_right fun hi => hx ⟨i, hi⟩
      rw [h0, zero_mul]
  have hend : ∑ i ∈ atEnd φ T, rowLik F g (y i) (pathAt φ θ i) b' (know i) < 0 := by
    refine Finset.sum_neg (fun i hi => ?_) ⟨e, mem_atEnd.2 he⟩
    rw [hT.2.2 i (mem_atEnd.1 hi)]
    exact log_neg (h.F_pos _) (h.F_lt_one _)
  have hsplit := posLik_split (F := F) (g := g) (φ := φ) (y := y) (know := know) θ T
  rw [← hb'def] at hsplit
  have : b' * (slopesAt F g ψ φ y know T m b R * (c R - c S)) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hb'.le hprod
  nlinarith

end Surpyval.DegradationPositiveEnds

#print axioms Surpyval.DegradationPositiveEnds.positive_best_iff
#print axioms Surpyval.DegradationPositiveEnds.endSlope_is
#print axioms Surpyval.DegradationPositiveEnds.positive_weibull_if_rises
#print axioms Surpyval.DegradationPositiveEnds.positive_loglogistic_if_rises
#print axioms Surpyval.DegradationPositiveEnds.positive_loglogistic_at_one
#print axioms Surpyval.DegradationPositiveEnds.positive_three_both_open
#print axioms Surpyval.DegradationPositiveEnds.positive_three_none
