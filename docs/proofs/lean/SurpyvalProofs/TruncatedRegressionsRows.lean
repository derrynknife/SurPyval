import SurpyvalProofs.TruncatedRegressionsCells
import SurpyvalProofs.GeneralLogConcave
import SurpyvalProofs.NormalRegression
import SurpyvalProofs.TiltedMean

/-!
# What a row adds, and the stretch integral

The model of `docs/proofs/truncated_regressions.rst`: the age `v` of a unit (or its log) has `z = x'k + b v` with one of the laws of `GeneralLogConcave.lean`, `b > 0`. The rows
are those of `NormalRegression.lean` (`LineRow`): a unit is at an age, or in a range, in a window, and each end may be infinite. Here are the log-likelihood (`lawLik`),
Lemma 3 (a), Theorem 1, the ceilings of a function of one linear number, and the facts about `J_AB(b) = log ∫_A^B e^(b v) dv`.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave

/-! ## The likelihood -/

/-- The chance to have failed by `v`, which may be infinite, where the unit's predictor is `μ` and `F` the law of `z = μ + b v`. -/
noncomputable def failedBy (F : ℝ → ℝ) (μ b : ℝ) : EReal → ℝ
  | ⊥ => 0
  | ⊤ => 1
  | (v : ℝ) => F (μ + b * v)

@[simp] lemma failedBy_bot (F : ℝ → ℝ) (μ b : ℝ) : failedBy F μ b ⊥ = 0 := rfl
@[simp] lemma failedBy_top (F : ℝ → ℝ) (μ b : ℝ) : failedBy F μ b ⊤ = 1 := rfl
@[simp] lemma failedBy_coe (F : ℝ → ℝ) (μ b v : ℝ) : failedBy F μ b (v : EReal) = F (μ + b * v) := rfl

/-- The chance to fail between `A` and `B`. -/
noncomputable def chanceIn (F : ℝ → ℝ) (μ b : ℝ) (A B : EReal) : ℝ := failedBy F μ b B - failedBy F μ b A

/-- What one unit of the row adds: the log of the chance of its range, or of the density at its age, given its window. -/
noncomputable def rowTerm (F g : ℝ → ℝ) (row : LineRow) (μ b : ℝ) : ℝ :=
  (match row.seen with
    | .at y => log (b * g (μ + b * y))
    | .within A B => log (chanceIn F μ b A B)) - log (chanceIn F μ b row.l row.r)

/-- The log-likelihood: `x i` are the covariates of row `i`, with a 1 in front for a constant. -/
noncomputable def lawLik {ι : Type*} [Fintype ι] {p : ℕ} (F g : ℝ → ℝ) (rows : ι → LineRow) (x : ι → Fin p → ℝ) (θ : (Fin p → ℝ) × ℝ) : ℝ :=
  ∑ i, (rows i).n * rowTerm F g (rows i) (x i ⬝ᵥ θ.1) θ.2

variable {F g ψ : ℝ → ℝ} {μ b : ℝ} {A B : EReal}

lemma failedBy_mono (h : LogConcaveLaw F g ψ) (hb : 0 < b) (hAB : A < B) : failedBy F μ b A < failedBy F μ b B := by
  induction A with
  | bot => induction B with
    | bot => exact absurd hAB (lt_irrefl _)
    | top => simp
    | coe v => simpa using h.F_pos _
  | top => exact absurd hAB (not_lt.2 le_top)
  | coe u => induction B with
    | bot => exact absurd hAB (not_lt.2 bot_le)
    | top => simpa using h.F_lt_one _
    | coe v => simp only [failedBy_coe]; exact h.strictMono (by have := mul_lt_mul_of_pos_left (EReal.coe_lt_coe_iff.1 hAB) hb; linarith)

lemma failedBy_mono' (h : LogConcaveLaw F g ψ) (hb : 0 < b) (hAB : A ≤ B) : failedBy F μ b A ≤ failedBy F μ b B := by
  rcases hAB.eq_or_lt with e | e
  · rw [e]
  · exact (failedBy_mono h hb e).le

lemma chanceIn_pos (h : LogConcaveLaw F g ψ) (hb : 0 < b) (hAB : A < B) : 0 < chanceIn F μ b A B := sub_pos.2 (failedBy_mono h hb hAB)

/-- **Lemma 3 (a)** of truncated_regressions.rst. What a row adds that is not an exact failure is at most 0. -/
theorem range_adds_at_most_zero (h : LogConcaveLaw F g ψ) {row : LineRow} (hr : row.Legal) (hs : row.seen = .within A B) (hb : 0 < b) (μ : ℝ) : rowTerm F g row μ b ≤ 0 := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, h1⟩ := hr
  subst hs
  simp only at h1
  obtain ⟨hl, hAB, hr⟩ := h1
  have a := chanceIn_pos (μ := μ) h hb hAB
  have c : chanceIn F μ b A B ≤ chanceIn F μ b l r := by
    have := failedBy_mono' (μ := μ) h hb hl; have := failedBy_mono' (μ := μ) h hb hr
    unfold chanceIn; linarith
  have := log_le_log a c
  show log (chanceIn F μ b A B) - log (chanceIn F μ b l r) ≤ 0
  linarith

/-! ## Theorem 1 -/

/-- The shape at a parameter value. -/
def shapeOf (p : ℕ) : (Fin p → ℝ) × ℝ →L[ℝ] ℝ := ContinuousLinearMap.snd ℝ (Fin p → ℝ) ℝ

/-- **Theorem 1** of truncated_regressions.rst. A plane for each row that is a ceiling of what one of its units adds gives, times the weights and summed, a ceiling of the
log-likelihood. If none of its slopes along the directions is above 0, the log-likelihood is nowhere on the cell above the plane's largest value at a point. -/
theorem likelihood_ceiling {ι : Type*} [Fintype ι] {p : ℕ} {rows : ι → LineRow} (hn : ∀ i, 0 < (rows i).n) {x : ι → Fin p → ℝ} {c : Cell ((Fin p → ℝ) × ℝ)}
    {pl : ι → Fin c.J → ℝ} {pl' : ι → Fin c.K → ℝ}
    (h : ∀ i, IsCeiling c (Members (shapeOf p)) (fun θ => rowTerm F g (rows i) (x i ⬝ᵥ θ.1) θ.2) (pl i) (pl' i)) :
    IsCeiling c (Members (shapeOf p)) (lawLik F g rows x) (fun j => ∑ i, (rows i).n * pl i j) (fun k => ∑ i, (rows i).n * pl' i k) ∧
      ∀ T, (∀ k, ∑ i, (rows i).n * pl' i k ≤ 0) → (∀ j, ∑ i, (rows i).n * pl i j ≤ T) → ∀ θ ∈ c.set, 0 < θ.2 → lawLik F g rows x θ ≤ T := by
  have a := sum_is_ceiling Finset.univ (fun i _ => (hn i).le) fun i _ => h i
  exact ⟨a, fun T h1 h2 θ hθ hb => le_of_ceiling a h1 h2 hθ hb⟩

/-! ## Ceilings of a function of one linear number -/

section one
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {c : Cell E} {M : Set E}

/-- Lemma 1 for a concave function `f` of a linear number: the tangent at `t0`. -/
lemma tangent_ceiling {f : ℝ → ℝ} {S : Set ℝ} (hf : ConcaveOn ℝ S f) (L : E →L[ℝ] ℝ) (hS : ∀ θ ∈ c.set, θ ∈ M → L θ ∈ S) {t0 m : ℝ} (h0 : t0 ∈ S) (hd : HasDerivAt f m t0) :
    IsCeiling c M (fun θ => f (L θ)) (fun j => f t0 + m * (L (c.P j) - t0)) fun k => m * L (c.D k) := by
  intro w w' hw hM
  have a := concave_le_tangent hf h0 (hS _ ⟨w, w', hw, rfl⟩ hM) hd.hasFDerivAt
  refine a.trans (le_of_eq ?_)
  have e : L (c.at w w') = ∑ j, w j * L (c.P j) + ∑ k, w' k * L (c.D k) := by simp [Cell.at]
  have e1 : ∑ j, w j * (f t0 + m * (L (c.P j) - t0)) = f t0 - m * t0 + m * ∑ j, w j * L (c.P j) := by
    have : ∀ j, w j * (f t0 + m * (L (c.P j) - t0)) = w j * (f t0 - m * t0) + m * (w j * L (c.P j)) := fun j => by ring
    simp only [this, Finset.sum_add_distrib, ← Finset.sum_mul, hw.one, ← Finset.mul_sum]; ring
  have e2 : ∑ k, w' k * (m * L (c.D k)) = m * ∑ k, w' k * L (c.D k) := by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun k _ => by ring
  rw [e1, e2]
  simp only [ContinuousLinearMap.toSpanSingleton_apply, smul_eq_mul, e]; ring

/-- Lemma 2 for a convex and continuous function `f` of a linear number: the corners, and the steepest slope `s` along each direction. -/
lemma corner_ceiling {f : ℝ → ℝ} (hf : ConvexOn ℝ univ f) (hc : Continuous f) (L : E →L[ℝ] ℝ) {s : ℝ → ℝ}
    (hs : ∀ k, ∀ u, Tendsto (fun t : ℝ => f (u + t * L (c.D k)) / t) atTop (𝓝 (s (L (c.D k))))) :
    IsCeiling c M (fun θ => f (L θ)) (fun j => f (L (c.P j))) fun k => s (L (c.D k)) := by
  intro w w' hw _
  have cv : ConvexOn ℝ c.set fun θ => f (L θ) := (hf.comp_linearMap L.toLinearMap).subset (subset_univ _) c.convex
  refine corners_are_ceiling cv ((hc.comp L.continuous).lowerSemicontinuous.lowerSemicontinuousOn _) (fun k => ⟨c.at w w', ⟨w, w', hw, rfl⟩, ?_⟩) w w' hw (mem_univ _)
  have := hs k (L (c.at w w'))
  simpa using this

end one

/-! ## The stretch integral -/

/-- The stretch from `A` to `B`. -/
noncomputable def stretch (A B : ℝ) : Measure ℝ := volume.restrict (Ioc A B)

/-- `J_AB(b) = log ∫_A^B e^(b v) dv`. -/
noncomputable def J (A B b : ℝ) : ℝ := log (tiltInt (stretch A B) id 0 b)

/-- The mean of `v` on the stretch under the density in proportion to `e^(b v)`. -/
noncomputable def meanIn (A B b : ℝ) : ℝ := tiltMean (stretch A B) id b

/-- Its variance. -/
noncomputable def varIn (A B b : ℝ) : ℝ := tiltVar (stretch A B) id b

section stretch
variable {A B : ℝ}

lemma tiltInt_stretch (hAB : A < B) (b : ℝ) : tiltInt (stretch A B) id 0 b = ∫ v in A..B, exp (b * v) := by
  rw [intervalIntegral.integral_of_le hAB.le, tiltInt, stretch]; simp

/-- It is the integral of the page. -/
lemma J_eq (hAB : A < B) (b : ℝ) : J A B b = log (∫ v in A..B, exp (b * v)) := by rw [J, tiltInt_stretch hAB]

instance : IsFiniteMeasure (stretch A B) := ⟨by simp [stretch]⟩

lemma stretch_low : ∀ᵐ v ∂stretch A B, A ≤ id v := (ae_restrict_mem measurableSet_Ioc).mono fun _ hv => hv.1.le
lemma stretch_high : ∀ᵐ v ∂stretch A B, id v ≤ B := (ae_restrict_mem measurableSet_Ioc).mono fun _ hv => hv.2

lemma stretch_vary (hAB : A < B) (c : ℝ) : ¬(id : ℝ → ℝ) =ᵐ[stretch A B] fun _ => c := by
  intro h
  have h1 : (stretch A B) {v | id v ≠ c} = 0 := h
  have h2 : volume (Ioc A B \ {c}) ≤ (stretch A B) {v | id v ≠ c} := by
    rw [stretch, Measure.restrict_apply' measurableSet_Ioc]
    exact measure_mono fun v hv => ⟨fun e => hv.2 e, hv.1⟩
  rw [h1] at h2
  have h3 : volume (Ioc A B) ≤ volume (Ioc A B \ {c}) + volume ({c} : Set ℝ) := (measure_mono fun v hv => by
    by_cases e : v = c
    · exact Or.inr e
    · exact Or.inl ⟨hv, e⟩).trans (measure_union_le _ _)
  rw [Real.volume_singleton, add_zero, Real.volume_Ioc] at h3
  have := ENNReal.ofReal_eq_zero.1 (le_antisymm (h3.trans h2) zero_le)
  linarith

lemma stretch_all (b : ℝ) : b ∈ interior (integrableExpSet (id : ℝ → ℝ) (stretch A B)) := bounded_all aemeasurable_id stretch_low stretch_high b

lemma stretch_ne (hAB : A < B) : stretch A B ≠ 0 := measure_ne_zero (stretch_vary hAB)

lemma whole_pos (hAB : A < B) (b : ℝ) : 0 < tiltInt (stretch A B) id 0 b := tiltInt_pos (stretch_all b) (stretch_ne hAB)

/-- The slope of `J` is the mean of `v`, that of the mean the variance, which is above 0; and the mean is in the stretch. -/
theorem J_slopes (hAB : A < B) (b : ℝ) : HasDerivAt (J A B) (meanIn A B b) b ∧ HasDerivAt (meanIn A B) (varIn A B b) b ∧ 0 < varIn A B b ∧ A ≤ meanIn A B b ∧ meanIn A B b ≤ B := by
  have hb := stretch_all (A := A) (B := B) b
  have p := whole_pos hAB b
  refine ⟨?_, hasDeriv_tiltMean hb p, tiltVar_pos hb p (stretch_vary hAB), tiltMean_mem aemeasurable_id stretch_low stretch_high (stretch_ne hAB) b⟩
  exact (hasDeriv_tiltInt hb 0).log p.ne'

lemma J_continuous (hAB : A < B) : Continuous (J A B) := continuous_iff_continuousAt.2 fun b => (J_slopes hAB b).1.continuousAt

/-- `J` is convex, strictly. -/
theorem J_convex (hAB : A < B) : StrictConvexOn ℝ univ (J A B) := by
  have m : StrictMono (meanIn A B) := strictMono_of_deriv_pos fun b => by rw [(J_slopes hAB b).2.1.deriv]; exact (J_slopes hAB b).2.2.1
  refine StrictMonoOn.strictConvexOn_of_deriv convex_univ (J_continuous hAB).continuousOn fun x _ y _ hxy => ?_
  rw [(J_slopes hAB x).1.deriv, (J_slopes hAB y).1.deriv]; exact m hxy

/-- `∫_A^B e^(b v) dv = (e^(b B) - e^(b A)) / b`. -/
lemma whole_eq (hAB : A < B) {b : ℝ} (hb : b ≠ 0) : tiltInt (stretch A B) id 0 b = (exp (b * B) - exp (b * A)) / b := by
  rw [tiltInt_stretch hAB]
  have d : ∀ v ∈ uIcc A B, HasDerivAt (fun v => exp (b * v) / b) (exp (b * v)) v := fun v _ => by
    have := (((hasDerivAt_id v).const_mul b).exp).div_const b
    refine this.congr_deriv ?_
    simp only [id, mul_one]; field_simp
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt d ((by fun_prop : Continuous fun v => exp (b * v)).intervalIntegrable _ _)]; ring

lemma J_zero (hAB : A < B) : J A B 0 = log (B - A) := by rw [J_eq hAB]; simp

/-- How `J` grows: between two lines whose slopes are as near to `B` as one likes. -/
lemma J_between (hAB : A < B) {b : ℝ} (hb : 0 ≤ b) : J A B b ≤ b * B + log (B - A) ∧ ∀ δ, 0 < δ → δ ≤ B - A → b * (B - δ) + log δ ≤ J A B b := by
  have int : ∀ a c, IntervalIntegrable (fun v => exp (b * v)) volume a c := fun a c => (by fun_prop : Continuous fun v => exp (b * v)).intervalIntegrable _ _
  have p := whole_pos hAB b
  rw [tiltInt_stretch hAB] at p
  constructor
  · rw [J_eq hAB]
    have : ∫ v in A..B, exp (b * v) ≤ ∫ _v in A..B, exp (b * B) := intervalIntegral.integral_mono_on hAB.le (int _ _) (by simp) fun v hv => exp_le_exp.2 (mul_le_mul_of_nonneg_left hv.2 hb)
    rw [intervalIntegral.integral_const, smul_eq_mul] at this
    have := log_le_log p this
    rw [log_mul (sub_pos.2 hAB).ne' (exp_pos _).ne', log_exp] at this; linarith
  · intro δ h0 h1
    rw [J_eq hAB]
    have a : ∫ _v in (B - δ)..B, exp (b * (B - δ)) ≤ ∫ v in (B - δ)..B, exp (b * v) :=
      intervalIntegral.integral_mono_on (by linarith) (by simp) (int _ _) fun v hv => exp_le_exp.2 (mul_le_mul_of_nonneg_left hv.1 hb)
    have c : ∫ v in (B - δ)..B, exp (b * v) ≤ ∫ v in A..B, exp (b * v) := by
      rw [← intervalIntegral.integral_add_adjacent_intervals (int A (B - δ)) (int (B - δ) B)]
      have : 0 ≤ ∫ v in A..(B - δ), exp (b * v) := intervalIntegral.integral_nonneg (by linarith) fun v _ => (exp_pos _).le
      linarith
    rw [intervalIntegral.integral_const, smul_eq_mul, sub_sub_cancel] at a
    have := log_le_log (by positivity) (a.trans c)
    rw [log_mul h0.ne' (exp_pos _).ne', log_exp] at this; linarith

/-- The steepest slope of `J` along a direction in which `b` grows at the speed `β ≥ 0` is `B β`. -/
theorem J_steepest (hAB : A < B) {β : ℝ} (hβ : 0 ≤ β) (u : ℝ) : Tendsto (fun t : ℝ => J A B (u + t * β) / t) atTop (𝓝 (B * β)) := by
  rcases hβ.eq_or_lt with rfl | hβ
  · simpa using tendsto_const_nhds.div_atTop (tendsto_id (α := ℝ) (x := atTop))
  have big : ∀ᶠ t : ℝ in atTop, 0 < t ∧ 0 ≤ u + t * β := by
    filter_upwards [eventually_gt_atTop 0, eventually_ge_atTop (-u / β)] with t h1 h2
    rw [div_le_iff₀ hβ] at h2; exact ⟨h1, by linarith⟩
  have lim : ∀ C k : ℝ, Tendsto (fun t : ℝ => ((u + t * β) * C + k) / t) atTop (𝓝 (β * C)) := fun C k => by
    have a : Tendsto (fun t : ℝ => (u * C + k) / t + β * C) atTop (𝓝 (0 + β * C)) := (tendsto_const_nhds.div_atTop tendsto_id).add_const _
    rw [zero_add] at a
    refine a.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with t ht; field_simp; ring
  refine tendsto_order.2 ⟨fun y hy => ?_, fun y hy => ?_⟩
  · -- a `δ` with `β (B - δ) > y`
    obtain ⟨δ, h0, h1, h2⟩ : ∃ δ, 0 < δ ∧ δ ≤ B - A ∧ y < β * (B - δ) := by
      refine ⟨min (B - A) ((B * β - y) / (2 * β)), lt_min (sub_pos.2 hAB) (div_pos (sub_pos.2 hy) (by positivity)), min_le_left _ _, ?_⟩
      have := mul_le_mul_of_nonneg_left (min_le_right (B - A) ((B * β - y) / (2 * β))) hβ.le
      have e : β * ((B * β - y) / (2 * β)) = (B * β - y) / 2 := by field_simp
      rw [e] at this; rw [mul_sub]; linarith
    filter_upwards [big, (lim (B - δ) (log δ)).eventually (lt_mem_nhds h2)] with t ht h3
    exact h3.trans_le (div_le_div_of_nonneg_right ((J_between hAB ht.2).2 δ h0 h1) ht.1.le)
  · have h2 : β * B < y := by rw [mul_comm]; exact hy
    filter_upwards [big, (lim B (log (B - A))).eventually (gt_mem_nhds h2)] with t ht h3
    exact (div_le_div_of_nonneg_right (J_between hAB ht.2).1 ht.1.le).trans_lt h3

end stretch

end Surpyval.TruncatedRegressions

#print axioms Surpyval.TruncatedRegressions.range_adds_at_most_zero
#print axioms Surpyval.TruncatedRegressions.likelihood_ceiling
#print axioms Surpyval.TruncatedRegressions.J_slopes
#print axioms Surpyval.TruncatedRegressions.J_convex
#print axioms Surpyval.TruncatedRegressions.J_steepest
