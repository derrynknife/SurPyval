import SurpyvalProofs.MeasureOffsetMomentsPlace

/-!
# One window for all units: when there is only one Weibull with an offset that has the three moments

Theorem 3 of `docs/proofs/moments_offset_windows.rst`. The window is `(a, b]` with `-∞ ≤ a < b ≤ ∞`. Two Weibulls with the offsets `γ₁ ≤ γ₂ < b` are taken that have the same mean, mean square and
mean cube given the window (`SameMoments`) and are not the same.

* `both_before` (part 1): if `γ₂ ≤ a`, both have the shape 1 and the same scale.
* `both_below_one` (part 2): in any case that is so, with `γ₂ ≤ a`, or both shapes are below 1 (the earlier law's is the lower one) and `γ₁ < γ₂`.
* `earlier_before_window` (part 3): if `b = ∞` then `γ₁ < a`.
* `law_of_exponential`: an Exponential with an offset of no more than `a` has the same law given the window whatever the offset is.

What this says of the answers of a sample, `AgesThroughWindows`, is at the end: `high_shape_only` (an answer with a shape above 1, or 1 and an offset after `a`, is the only one),
`exponential_answers` (if one has the shape 1 and an offset of no more than `a` the answers are all the Weibulls with this shape and scale and such an offset), `low_shapes_two` (if there are neither
there is at most one with an offset of no more than `a`, and with `b = ∞` at most one with a larger offset).
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.MeasureOffsetMomentsWindow

open MeasureOffsetMomentsTurns MeasureOffsetMomentsSlopes MeasureOffsetMomentsLaw MeasureOffsetMomentsPlace

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## Laws of rising functions of one Exponential -/

/-- Where the distribution functions of `Q₁ S` and `Q₂ S` take turns, so do `Q₁` and `Q₂`, in the same order and with the other signs. -/
theorem places_turn {Q₁ Q₂ : ℝ → ℝ} (m₁ : Measurable Q₁) (m₂ : Measurable Q₂) (s₁ : StrictMonoOn Q₁ (Ioi 0)) (s₂ : StrictMonoOn Q₂ (Ioi 0)) {σ : ℝ} {k : ℕ}
    (h : TurnsFrom σ k (distGap (expo.map Q₁) (expo.map Q₂)) univ) : TurnsFrom (-σ) k (fun s => Q₁ s - Q₂ s) (Ioi 0) := by
  have i1 : IsProbabilityMeasure (expo.map Q₁) := (Measure.isProbabilityMeasure_map_iff m₁.aemeasurable).mpr inferInstance
  have i2 : IsProbabilityMeasure (expo.map Q₂) := (Measure.isProbabilityMeasure_map_iff m₂.aemeasurable).mpr inferInstance
  have some : ∀ {P R : ℝ → ℝ} (_ : Measurable P) (_ : Measurable R) {x : ℝ}, expo.real (R ⁻¹' Iic x) < expo.real (P ⁻¹' Iic x) → ∃ s, 0 < s ∧ P s ≤ x ∧ x < R s := by
    intro P R mP mR x hx
    by_contra q
    push Not at q
    refine absurd hx (not_lt.mpr ?_)
    rw [Measure.real, Measure.real]
    refine ENNReal.toReal_mono (measure_ne_top _ _) (measure_mono_ae ?_)
    filter_upwards [expo_after] with s hs hP using q s hs hP
  have e : ∀ x, distGap (expo.map Q₁) (expo.map Q₂) x = expo.real (Q₁ ⁻¹' Iic x) - expo.real (Q₂ ⁻¹' Iic x) := fun x => by
    rw [distGap, cdf_eq_real, cdf_eq_real, map_measureReal_apply m₁ measurableSet_Iic, map_measureReal_apply m₂ measurableSet_Iic]
  obtain ⟨z, hz, h⟩ := h
  have pick : ∀ i, ∃ s, i < k → 0 < s ∧ (0 < σ * (-1) ^ i → Q₁ s ≤ z i ∧ z i < Q₂ s) ∧ (σ * (-1) ^ i < 0 → Q₂ s ≤ z i ∧ z i < Q₁ s) := fun i => by
    by_cases hi : i < k
    swap
    · exact ⟨0, fun q => absurd q hi⟩
    have := (h i hi).2
    rw [e] at this
    rcases lt_trichotomy (σ * (-1) ^ i) 0 with q | q | q
    · obtain ⟨s, s0, k1, k2⟩ := some (x := z i) m₂ m₁ (by
        by_contra r
        have := mul_nonpos_of_nonpos_of_nonneg q.le (sub_nonneg.mpr (not_lt.mp r)); linarith)
      exact ⟨s, fun _ => ⟨s0, fun r => absurd r (not_lt.mpr q.le), fun _ => ⟨k1, k2⟩⟩⟩
    · rw [q, zero_mul] at this; exact absurd this (lt_irrefl 0)
    · obtain ⟨s, s0, k1, k2⟩ := some (x := z i) m₁ m₂ (by
        by_contra r
        have := mul_nonpos_of_nonneg_of_nonpos q.le (sub_nonpos.mpr (not_lt.mp r)); linarith)
      exact ⟨s, fun _ => ⟨s0, fun _ => ⟨k1, k2⟩, fun r => absurd r (not_lt.mpr q.le)⟩⟩
  choose s hs using pick
  have nz : ∀ i < k, σ * (-1) ^ i ≠ 0 := fun i hi q => by have := (h i hi).2; rw [q, zero_mul] at this; exact lt_irrefl _ this
  refine ⟨s, steps_lt fun i hi => ?_, fun i hi => ⟨(hs i hi).1, ?_⟩⟩
  · obtain ⟨a0, a1, a2⟩ := hs i (by omega)
    obtain ⟨b0, b1, b2⟩ := hs (i + 1) hi
    have l := hz i (i + 1) (by omega) hi
    rw [pow_succ] at b1 b2
    rcases lt_or_gt_of_ne (nz i (by omega)) with q | q
    · exact (s₂.lt_iff_lt a0 b0).mp ((a2 q).1.trans_lt (l.trans (b1 (by linarith)).2))
    · exact (s₁.lt_iff_lt a0 b0).mp ((a1 q).1.trans_lt (l.trans (b2 (by linarith)).2))
  · rcases lt_or_gt_of_ne (nz i hi) with q | q
    · have := (hs i hi).2.2 q
      have : 0 < -(σ * (-1) ^ i) * (Q₁ (s i) - Q₂ (s i)) := mul_pos (by linarith) (by linarith)
      linarith
    · have := (hs i hi).2.1 q
      have : 0 < (σ * (-1) ^ i) * (Q₂ (s i) - Q₁ (s i)) := mul_pos q (by linarith)
      linarith

/-! ## The distribution functions of two laws in one window -/

section Window

variable {γ α β : ℝ} {a : WithBot ℝ} {b : WithTop ℝ}

/-- Up to the offset and up to the window the distribution function is 0. -/
lemma dist_zero (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) {x : ℝ} (hx : x ≤ γ ∨ (x : WithBot ℝ) ≤ a) : cdf (lawGiven γ α β a b) x = 0 := by
  rw [dist_given hα hβ h]
  split_ifs with h1 h2
  · rfl
  · exfalso
    rcases hx with hx | hx
    · exact absurd (h.1.trans h2) (not_lt.mpr (WithTop.coe_le_coe.mpr hx))
    · obtain ⟨y, hy⟩ := h.2
      have := WithTop.coe_lt_coe.mp (hy.2.trans_lt h2)
      exact absurd (hx.trans_lt hy.1) (not_lt.mpr (WithBot.coe_le_coe.mpr this.le))
  · have h1 := not_lt.mp h1
    have : hazard γ α β x = hazardAt γ α β a := by
      rcases hx with hx | hx
      · have := hazardAt_le (γ := γ) hα hβ h1
        rw [hazard_before hx] at this ⊢
        exact (le_antisymm this (hazardAt_nonneg hα hβ)).symm
      · rw [le_antisymm h1 hx]; rfl
    rw [distGiven, this]; simp

/-- From the end of the window on it is 1. -/
lemma dist_one (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) {x : ℝ} (hx : b ≤ x) : cdf (lawGiven γ α β a b) x = 1 := by
  obtain ⟨y, hy⟩ := h.2
  have := WithTop.coe_le_coe.mp (hy.2.trans hx)
  rw [dist_given hα hβ h, ite_eq_right (not_lt.mpr (hy.1.le.trans (WithBot.coe_le_coe.mpr this)))]
  split_ifs with h2
  · rfl
  · have e : b = x := le_antisymm hx (not_lt.mp h2)
    subst e
    exact div_self (chance_above hα hβ h).1.ne'

/-- After the offset and inside the window it is above 0. -/
lemma dist_pos (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) {x : ℝ} (h1 : γ < x) (h2 : a < x) : 0 < cdf (lawGiven γ α β a b) x := by
  rw [dist_given hα hβ h, ite_eq_right (not_lt.mpr h2.le)]
  split_ifs
  · exact one_pos
  · refine div_pos ?_ (chance_above hα hβ h).1
    rw [sub_pos, exp_lt_one_iff]; linarith [hazardAt_lt hα hβ h1 h2]

/-- The factor of the density given the window. -/
noncomputable def factor (γ α β : ℝ) (a : WithBot ℝ) (b : WithTop ℝ) : ℝ := exp (hazardAt γ α β a) / chanceIn γ α β a b

lemma factor_pos (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) : 0 < factor γ α β a b := div_pos (exp_pos _) (chance_above hα hβ h).1

/-- The ages after `γ` and inside the window. -/
def inside (γ : ℝ) (a : WithBot ℝ) (b : WithTop ℝ) : Set ℝ := {x | γ < x ∧ (a < (x : WithBot ℝ) ∧ (x : WithTop ℝ) < b)}

lemma inside_connected : (inside γ a b).OrdConnected := ⟨fun _ hx _ hy _ hz => ⟨hx.1.trans_le hz.1, hx.2.1.trans_le (WithBot.coe_le_coe.mpr hz.1),
  (WithTop.coe_le_coe.mpr hz.2).trans_lt hy.2.2⟩⟩

lemma inside_open : IsOpen (inside γ a b) := by
  have h1 : IsOpen {x : ℝ | a < x} := by
    induction a using WithBot.recBotCoe with
    | bot => simp [WithBot.bot_lt_coe]
    | coe a => simp only [WithBot.coe_lt_coe]; exact isOpen_Ioi
  have h2 : IsOpen {x : ℝ | (x : WithTop ℝ) < b} := by
    induction b using WithTop.recTopCoe with
    | top => simp [WithTop.coe_lt_top]
    | coe b => simp only [WithTop.coe_lt_coe]; exact isOpen_Iio
  exact isOpen_Ioi.inter (h1.inter h2)

/-- There the slope of the distribution function is the density given the window. -/
lemma dist_slope (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) {x : ℝ} (hx : x ∈ inside γ a b) :
    HasDerivAt (cdf (lawGiven γ α β a b)) (factor γ α β a b * rateAt γ (α ^ (-β)) β x) x := by
  have x0 := sub_pos.mpr hx.1
  have near : ∀ᶠ y in 𝓝 x, y ∈ inside γ a b := inside_open.mem_nhds hx
  have d1 : HasDerivAt (fun y => α ^ (-β) * (y - γ) ^ β) (α ^ (-β) * (1 * β * (x - γ) ^ (β - 1))) x :=
    (((hasDerivAt_id x).sub_const γ).rpow_const (Or.inl x0.ne')).const_mul _
  have d2 := (((d1.sub_const (hazardAt γ α β a)).neg.exp).const_sub 1).div_const (chanceIn γ α β a b)
  refine (d2.congr_deriv ?_).congr_of_eventuallyEq ?_
  · simp only [Pi.neg_apply]
    rw [neg_sub, sub_eq_add_neg, exp_add, factor, rateAt]; ring
  · filter_upwards [near] with y hy
    rw [dist_given hα hβ h, ite_eq_right (not_lt.mpr hy.2.1.le), ite_eq_right (not_lt.mpr hy.2.2.le), distGiven, hazard_by_rate hα, ite_eq_right (not_le.mpr hy.1)]
    rfl

/-- At the left end, and at the right. -/
lemma left_end (h : Sees γ a b) : ∃ u : ℝ, (u ≤ γ ∨ (u : WithBot ℝ) ≤ a) ∧ (∀ x, u < x → γ < x ∧ a < x) ∧ ∀ z ∈ inside γ a b, ∀ᶠ x in 𝓝[>] u, x ∈ inside γ a b ∧ x < z := by
  obtain ⟨u, h1, h2, h3⟩ : ∃ u : ℝ, (u ≤ γ ∨ (u : WithBot ℝ) ≤ a) ∧ (∀ x, u < x → γ < x ∧ a < (x : WithBot ℝ)) ∧ ∀ z ∈ inside γ a b, u < z := by
    induction a using WithBot.recBotCoe with
    | bot => exact ⟨γ, Or.inl le_rfl, fun x hx => ⟨hx, WithBot.bot_lt_coe x⟩, fun z hz => hz.1⟩
    | coe a =>
      refine ⟨max γ a, ?_, fun x hx => ⟨(le_max_left _ _).trans_lt hx, WithBot.coe_lt_coe.mpr ((le_max_right _ _).trans_lt hx)⟩, fun z hz => max_lt hz.1 (WithBot.coe_lt_coe.mp hz.2.1)⟩
      rcases le_total γ a with q | q
      · exact Or.inr (by rw [max_eq_right q])
      · exact Or.inl (by rw [max_eq_left q])
  refine ⟨u, h1, h2, fun z hz => ?_⟩
  filter_upwards [Ioo_mem_nhdsGT (h3 z hz)] with x hx
  exact ⟨⟨(h2 x hx.1).1, (h2 x hx.1).2, (WithTop.coe_lt_coe.mpr hx.2).trans hz.2.2⟩, hx.2⟩

end Window

section Two

variable {γ₁ α₁ β₁ γ₂ α₂ β₂ : ℝ} {a : WithBot ℝ} {b : WithTop ℝ}

lemma sees_earlier (hγ : γ₁ ≤ γ₂) (h : Sees γ₂ a b) : Sees γ₁ a b := ⟨(WithTop.coe_le_coe.mpr hγ).trans_lt h.1, h.2⟩

/-- At the right end the difference of the distribution functions goes to 0. -/
lemma right_end (hα₁ : 0 < α₁) (hβ₁ : 0 < β₁) (hα₂ : 0 < α₂) (hβ₂ : 0 < β₂) (hγ : γ₁ ≤ γ₂) (h : Sees γ₂ a b) :
    ∃ r : Filter ℝ, r.NeBot ∧ (∀ z ∈ inside γ₂ a b, ∀ᶠ x in r, x ∈ inside γ₂ a b ∧ z < x) ∧
      Tendsto (distGap (lawGiven γ₁ α₁ β₁ a b) (lawGiven γ₂ α₂ β₂ a b)) r (𝓝 0) := by
  have h' := sees_earlier hγ h
  have p1 := law_is_probability hα₁ hβ₁ h'
  have p2 := law_is_probability hα₂ hβ₂ h
  induction b using WithTop.recTopCoe with
  | top =>
    refine ⟨atTop, inferInstance, fun z hz => ?_, ?_⟩
    · filter_upwards [eventually_gt_atTop z] with x hx
      exact ⟨⟨hz.1.trans hx, hz.2.1.trans (WithBot.coe_lt_coe.mpr hx), WithTop.coe_lt_top x⟩, hx⟩
    · have := (tendsto_cdf_atTop (lawGiven γ₁ α₁ β₁ a ⊤)).sub (tendsto_cdf_atTop (lawGiven γ₂ α₂ β₂ a ⊤))
      rw [sub_self] at this; exact this
  | coe b =>
    refine ⟨𝓝[<] b, inferInstance, fun z hz => ?_, ?_⟩
    · filter_upwards [Ioo_mem_nhdsLT (WithTop.coe_lt_coe.mp hz.2.2)] with x hx
      exact ⟨⟨hz.1.trans hx.1, hz.2.1.trans (WithBot.coe_lt_coe.mpr hx.1), WithTop.coe_lt_coe.mpr hx.2⟩, hx.1⟩
    · have c := (distGap_cont (law_continuous hα₁ hβ₁ h') (law_continuous hα₂ hβ₂ h)).tendsto b
      have e : distGap (lawGiven γ₁ α₁ β₁ a b) (lawGiven γ₂ α₂ β₂ a b) b = 0 := by rw [distGap, dist_one hα₁ hβ₁ h' le_rfl, dist_one hα₂ hβ₂ h le_rfl, sub_self]
      rw [e] at c
      exact c.mono_left nhdsWithin_le_nhds

/-- The slope of the difference. -/
noncomputable def densGap (γ₁ α₁ β₁ γ₂ α₂ β₂ : ℝ) (a : WithBot ℝ) (b : WithTop ℝ) (x : ℝ) : ℝ :=
  factor γ₁ α₁ β₁ a b * rateAt γ₁ (α₁ ^ (-β₁)) β₁ x - factor γ₂ α₂ β₂ a b * rateAt γ₂ (α₂ ^ (-β₂)) β₂ x

/-- The log of the ratio of the densities given the window, which has the sign of their difference. -/
noncomputable def logRatioAt (γ₁ α₁ β₁ γ₂ α₂ β₂ : ℝ) (a : WithBot ℝ) (b : WithTop ℝ) (x : ℝ) : ℝ :=
  log (factor γ₁ α₁ β₁ a b) + log (rateAt γ₁ (α₁ ^ (-β₁)) β₁ x) - (log (factor γ₂ α₂ β₂ a b) + log (rateAt γ₂ (α₂ ^ (-β₂)) β₂ x))

lemma distGap_slope (hα₁ : 0 < α₁) (hβ₁ : 0 < β₁) (hα₂ : 0 < α₂) (hβ₂ : 0 < β₂) (hγ : γ₁ ≤ γ₂) (h : Sees γ₂ a b) {x : ℝ} (hx : x ∈ inside γ₂ a b) :
    HasDerivAt (distGap (lawGiven γ₁ α₁ β₁ a b) (lawGiven γ₂ α₂ β₂ a b)) (densGap γ₁ α₁ β₁ γ₂ α₂ β₂ a b x) x :=
  (dist_slope hα₁ hβ₁ (sees_earlier hγ h) ⟨hγ.trans_lt hx.1, hx.2⟩).sub (dist_slope hα₂ hβ₂ h hx)

lemma log_sign {u v : ℝ} (hu : 0 < u) (hv : 0 < v) (τ : ℝ) (h : 0 < τ * (u - v)) : 0 < τ * (log u - log v) := by
  rcases lt_trichotomy u v with q | q | q
  · have : τ < 0 := by by_contra k; have := mul_nonpos_of_nonneg_of_nonpos (not_lt.mp k) (sub_nonpos.mpr q.le); linarith
    exact mul_pos_of_neg_of_neg this (sub_neg.mpr (log_lt_log hu q))
  · rw [q, sub_self, mul_zero] at h; exact absurd h (lt_irrefl 0)
  · have : 0 < τ := by by_contra k; have := mul_nonpos_of_nonpos_of_nonneg (not_lt.mp k) (sub_nonneg.mpr q.le); linarith
    exact mul_pos this (sub_pos.mpr (log_lt_log hv q))

/-- **From the densities to `N`**: where the difference of the densities given the window takes turns at `k + 1` points, `N` does at `k`. -/
lemma dens_to_N (hα₁ : 0 < α₁) (hβ₁ : 0 < β₁) (hα₂ : 0 < α₂) (hβ₂ : 0 < β₂) (hγ : γ₁ ≤ γ₂) (h : Sees γ₂ a b) {σ : ℝ} {k : ℕ}
    (ht : TurnsFrom σ (k + 1) (densGap γ₁ α₁ β₁ γ₂ α₂ β₂ a b) (inside γ₂ a b)) :
    TurnsFrom (-σ) k (N γ₁ (α₁ ^ (-β₁)) β₁ γ₂ (α₂ ^ (-β₂)) β₂) (Ioi γ₂) := by
  have c1 := rpow_pos_of_pos hα₁ (-β₁)
  have c2 := rpow_pos_of_pos hα₂ (-β₂)
  have f1 := factor_pos hα₁ hβ₁ (sees_earlier hγ h)
  have f2 := factor_pos hα₂ hβ₂ h
  have L : TurnsFrom σ (k + 1) (logRatioAt γ₁ α₁ β₁ γ₂ α₂ β₂ a b) (inside γ₂ a b) := ht.congr_sign fun x hx τ q => by
    have r1 := rateAt_above c1 hβ₁ (hγ.trans_lt hx.1)
    have r2 := rateAt_above c2 hβ₂ hx.1
    have := log_sign (mul_pos f1 r1) (mul_pos f2 r2) τ q
    rwa [log_mul f1.ne' r1.ne', log_mul f2.ne' r2.ne'] at this
  refine (slope_turns inside_connected (fun x hx => ?_) L).mono fun x hx => hx.1
  exact ((logSlope_is_slope c1 hβ₁ (hγ.trans_lt hx.1)).const_add _).sub ((logSlope_is_slope c2 hβ₂ hx.1).const_add _)

/-- The same mean, mean square and mean cube given the window. -/
def SameMoments (γ₁ α₁ β₁ γ₂ α₂ β₂ : ℝ) (a : WithBot ℝ) (b : WithTop ℝ) : Prop :=
  ∀ k : ℕ, 1 ≤ k → k ≤ 3 → momentGiven γ₁ α₁ β₁ k a b = momentGiven γ₂ α₂ β₂ k a b

/-- By Theorem 1 the difference then takes turns at four points, if the laws are not the same. -/
lemma four_turns (hα₁ : 0 < α₁) (hβ₁ : 0 < β₁) (hα₂ : 0 < α₂) (hβ₂ : 0 < β₂) (h1 : Sees γ₁ a b) (h2 : Sees γ₂ a b) (hs : SameMoments γ₁ α₁ β₁ γ₂ α₂ β₂ a b)
    (hne : cdf (lawGiven γ₁ α₁ β₁ a b) ≠ cdf (lawGiven γ₂ α₂ β₂ a b)) : TakesTurns 4 (distGap (lawGiven γ₁ α₁ β₁ a b) (lawGiven γ₂ α₂ β₂ a b)) univ := by
  have p1 := law_is_probability hα₁ hβ₁ h1
  have p2 := law_is_probability hα₂ hβ₂ h2
  have e : ∀ k : ℕ, 1 ≤ k → k ≤ 3 → ∫ x, x ^ k ∂lawGiven γ₁ α₁ β₁ a b = ∫ x, x ^ k ∂lawGiven γ₂ α₂ β₂ a b := fun k k1 k3 => by
    rw [← moment_is_of_law hα₁ hβ₁ h1, ← moment_is_of_law hα₂ hβ₂ h2, hs k k1 k3]
  exact same_cube_turns (law_continuous hα₁ hβ₁ h1) (law_continuous hα₂ hβ₂ h2) hne (moment_finite hα₁ hβ₁ h1 3) (moment_finite hα₂ hβ₂ h2 3)
    (by simpa using e 1 (by norm_num) (by norm_num)) (e 2 (by norm_num) (by norm_num)) (e 3 (by norm_num) (by norm_num))

/-- Both laws start at the same place: then they are the same law. -/
lemma same_start_same_law (hα₁ : 0 < α₁) (hβ₁ : 0 < β₁) (hα₂ : 0 < α₂) (hβ₂ : 0 < β₂) (hγ : γ₁ ≤ γ₂) (h : Sees γ₂ a b) (hs : SameMoments γ₁ α₁ β₁ γ₂ α₂ β₂ a b)
    (hst : γ₁ = γ₂ ∨ (γ₂ : WithBot ℝ) ≤ a) : cdf (lawGiven γ₁ α₁ β₁ a b) = cdf (lawGiven γ₂ α₂ β₂ a b) := by
  have h' := sees_earlier hγ h
  by_contra hne
  have t := four_turns hα₁ hβ₁ hα₂ hβ₂ h' h hs hne
  obtain ⟨u, hu, hu', hl⟩ := left_end h
  have zero : ∀ x, x ≤ γ₂ ∨ (x : WithBot ℝ) ≤ a → distGap (lawGiven γ₁ α₁ β₁ a b) (lawGiven γ₂ α₂ β₂ a b) x = 0 := fun x hx => by
    have hx1 : x ≤ γ₁ ∨ (x : WithBot ℝ) ≤ a := by
      rcases hx with hx | hx
      · rcases hst with q | q
        · exact Or.inl (q ▸ hx)
        · exact Or.inr ((WithBot.coe_le_coe.mpr hx).trans q)
      · exact Or.inr hx
    rw [distGap, dist_zero hα₁ hβ₁ h' hx1, dist_zero hα₂ hβ₂ h hx, sub_self]
  have sup : ∀ σ : ℝ, ∀ k, TurnsFrom σ k (distGap (lawGiven γ₁ α₁ β₁ a b) (lawGiven γ₂ α₂ β₂ a b)) univ →
      TurnsFrom σ k (distGap (lawGiven γ₁ α₁ β₁ a b) (lawGiven γ₂ α₂ β₂ a b)) (inside γ₂ a b) := fun σ k ⟨z, hz, q⟩ => by
    refine ⟨z, hz, fun i hi => ⟨?_, (q i hi).2⟩⟩
    have n0 : distGap (lawGiven γ₁ α₁ β₁ a b) (lawGiven γ₂ α₂ β₂ a b) (z i) ≠ 0 := fun e => by have := (q i hi).2; rw [e, mul_zero] at this; exact lt_irrefl _ this
    refine ⟨not_le.mp fun k => n0 (zero _ (Or.inl k)), not_le.mp fun k => n0 (zero _ (Or.inr k)), not_le.mp fun k => n0 ?_⟩
    rw [distGap, dist_one hα₁ hβ₁ h' k, dist_one hα₂ hβ₂ h k, sub_self]
  obtain ⟨r, r0, hr, tr⟩ := right_end (a := a) (b := b) hα₁ hβ₁ hα₂ hβ₂ hγ h
  have tl : Tendsto (distGap (lawGiven γ₁ α₁ β₁ a b) (lawGiven γ₂ α₂ β₂ a b)) (𝓝[>] u) (𝓝 0) := by
    have p1 := law_is_probability hα₁ hβ₁ h'
    have p2 := law_is_probability hα₂ hβ₂ h
    have c := (distGap_cont (law_continuous hα₁ hβ₁ h') (law_continuous hα₂ hβ₂ h)).tendsto u
    rw [zero u hu] at c
    exact c.mono_left nhdsWithin_le_nhds
  have no : ∀ σ : ℝ, TurnsFrom σ 4 (distGap (lawGiven γ₁ α₁ β₁ a b) (lawGiven γ₂ α₂ β₂ a b)) univ → TurnsFrom (-σ) 4 (N γ₁ (α₁ ^ (-β₁)) β₁ γ₂ (α₂ ^ (-β₂)) β₂) (Ioi γ₂) := fun σ q =>
    dens_to_N hα₁ hβ₁ hα₂ hβ₂ hγ h (slope_turns_both inside_connected (fun x hx => distGap_slope hα₁ hβ₁ hα₂ hβ₂ hγ h hx) hl hr tl tr (sup σ 4 q))
  refine N_four_turns (c₁ := α₁ ^ (-β₁)) hγ (rpow_pos_of_pos hα₂ (-β₂)) hβ₁ hβ₂ (takesTurns_iff.mpr ?_)
  rcases takesTurns_iff.mp t with q | q
  · exact Or.inr (no _ q)
  · exact Or.inl (by simpa using no _ q)

/-- Two that are the same law given the window are the same Weibull, or both have the shape 1 and the same scale and offsets up to the window. -/
lemma same_law_same_weibull (hα₁ : 0 < α₁) (hβ₁ : 0 < β₁) (hα₂ : 0 < α₂) (hβ₂ : 0 < β₂) (hγ : γ₁ ≤ γ₂) (h : Sees γ₂ a b)
    (e : cdf (lawGiven γ₁ α₁ β₁ a b) = cdf (lawGiven γ₂ α₂ β₂ a b)) : (β₁ = β₂ ∧ α₁ = α₂) ∧ (γ₁ = γ₂ ∨ β₁ = 1) := by
  obtain ⟨u, -, -, hl⟩ := left_end h
  obtain ⟨y, hy⟩ : (inside γ₂ a b).Nonempty := by
    obtain ⟨h1, x, hx⟩ := h
    obtain ⟨d, d1, d2⟩ : ∃ d : ℝ, (d : WithTop ℝ) < b ∧ γ₂ < d := by
      obtain ⟨d, d1, d2⟩ := exists_between h1
      lift d to ℝ using (d2.trans_le le_top).ne
      exact ⟨d, d2, WithTop.coe_lt_coe.mp d1⟩
    induction a using WithBot.recBotCoe with
    | bot => exact ⟨d, d2, WithBot.bot_lt_coe d, d1⟩
    | coe a =>
      have hx1 := WithBot.coe_lt_coe.mp hx.1
      have ab : (a : WithTop ℝ) < b := (WithTop.coe_lt_coe.mpr hx1).trans_le hx.2
      obtain ⟨d', e1, e2⟩ := exists_between ab
      lift d' to ℝ using (e2.trans_le le_top).ne
      refine ⟨max d d', d2.trans_le (le_max_left _ _), WithBot.coe_lt_coe.mpr ((WithTop.coe_lt_coe.mp e1).trans_le (le_max_right _ _)), ?_⟩
      rcases max_choice d d' with q | q <;> rw [q] <;> assumption
  obtain ⟨y', hy', hyy⟩ := (hl y hy).exists
  have c1 := rpow_pos_of_pos hα₁ (-β₁)
  have c2 := rpow_pos_of_pos hα₂ (-β₂)
  have f1 := factor_pos hα₁ hβ₁ (sees_earlier hγ h)
  have f2 := factor_pos hα₂ hβ₂ h
  have sub : Ioo y' y ⊆ inside γ₂ a b := fun x hx => inside_connected.out hy' hy ⟨hx.1.le, hx.2.le⟩
  have flat : ∀ x ∈ Ioo y' y, N γ₁ (α₁ ^ (-β₁)) β₁ γ₂ (α₂ ^ (-β₂)) β₂ x = 0 := fun x hx => by
    have dz : ∀ z ∈ Ioo y' y, densGap γ₁ α₁ β₁ γ₂ α₂ β₂ a b z = 0 := fun z hz => by
      refine (distGap_slope hα₁ hβ₁ hα₂ hβ₂ hγ h (sub hz)).unique ((hasDerivAt_const z (0 : ℝ)).congr_of_eventuallyEq (Eventually.of_forall fun w => ?_))
      rw [distGap, e, sub_self]
    have lz : ∀ z ∈ Ioo y' y, logRatioAt γ₁ α₁ β₁ γ₂ α₂ β₂ a b z = 0 := fun z hz => by
      have r1 := rateAt_above c1 hβ₁ (hγ.trans_lt (sub hz).1)
      have r2 := rateAt_above c2 hβ₂ (sub hz).1
      have := sub_eq_zero.mp (dz z hz)
      rw [logRatioAt, ← log_mul f1.ne' r1.ne', ← log_mul f2.ne' r2.ne', this, sub_self]
    have d := ((logSlope_is_slope c1 hβ₁ (hγ.trans_lt (sub hx).1)).const_add (log (factor γ₁ α₁ β₁ a b))).sub
      ((logSlope_is_slope c2 hβ₂ (sub hx).1).const_add (log (factor γ₂ α₂ β₂ a b)))
    exact d.unique ((hasDerivAt_const x (0 : ℝ)).congr_of_eventuallyEq (by filter_upwards [isOpen_Ioo.mem_nhds hx] with w hw using lz w hw))
  have : Same γ₁ (α₁ ^ (-β₁)) β₁ γ₂ (α₂ ^ (-β₂)) β₂ := by
    by_contra q
    obtain ⟨x, hx, hn⟩ := N_on_a_stretch hγ c2 hβ₁ hβ₂ q hy'.1.le hyy
    exact hn (flat x hx)
  obtain ⟨⟨e1, e2⟩, e3⟩ := this
  subst e1
  exact ⟨⟨rfl, rpow_left_injOn (neg_ne_zero.mpr hβ₁.ne') hα₁.le hα₂.le e2⟩, e3⟩

/-- **Theorem 3, part 1**. If two Weibulls that are not the same have the same mean, mean square and mean cube given the window, and both offsets are no more than its start, both have the shape 1
and the same scale. -/
theorem both_before (hα₁ : 0 < α₁) (hβ₁ : 0 < β₁) (hα₂ : 0 < α₂) (hβ₂ : 0 < β₂) (hγ : γ₁ ≤ γ₂) (hb : (γ₂ : WithTop ℝ) < b) (hab : (span a b).Nonempty)
    (hs : SameMoments γ₁ α₁ β₁ γ₂ α₂ β₂ a b) (hne : (γ₁, α₁, β₁) ≠ (γ₂, α₂, β₂)) (ha : (γ₂ : WithBot ℝ) ≤ a) : (β₁ = 1 ∧ β₂ = 1) ∧ α₁ = α₂ := by
  obtain ⟨⟨e1, e2⟩, e3⟩ := same_law_same_weibull hα₁ hβ₁ hα₂ hβ₂ hγ ⟨hb, hab⟩ (same_start_same_law hα₁ hβ₁ hα₂ hβ₂ hγ ⟨hb, hab⟩ hs (Or.inr ha))
  have : β₁ = 1 := e3.resolve_left fun q => hne (by rw [e1, e2, q])
  exact ⟨⟨this, e1 ▸ this⟩, e2⟩

/-- An offset after the start of the window and another before it: `N` of Theorem 2 then takes turns at three points, from above 0. -/
lemma later_turns (hα₁ : 0 < α₁) (hβ₁ : 0 < β₁) (hα₂ : 0 < α₂) (hβ₂ : 0 < β₂) (hγ : γ₁ < γ₂) (h : Sees γ₂ a b) (ha : a < (γ₂ : WithBot ℝ))
    (hs : SameMoments γ₁ α₁ β₁ γ₂ α₂ β₂ a b) : TurnsFrom 1 3 (N γ₁ (α₁ ^ (-β₁)) β₁ γ₂ (α₂ ^ (-β₂)) β₂) (Ioi γ₂) := by
  have h' := sees_earlier hγ.le h
  have p1 := law_is_probability hα₁ hβ₁ h'
  have p2 := law_is_probability hα₂ hβ₂ h
  have at2 : 0 < distGap (lawGiven γ₁ α₁ β₁ a b) (lawGiven γ₂ α₂ β₂ a b) γ₂ := by
    rw [distGap, dist_zero hα₂ hβ₂ h (Or.inl le_rfl), sub_zero]; exact dist_pos hα₁ hβ₁ h' hγ ha
  have hne : cdf (lawGiven γ₁ α₁ β₁ a b) ≠ cdf (lawGiven γ₂ α₂ β₂ a b) := fun e => by rw [distGap, e, sub_self] at at2; exact lt_irrefl _ at2
  have t := four_turns hα₁ hβ₁ hα₂ hβ₂ h' h hs hne
  have early : ∀ x ≤ γ₂, 0 ≤ distGap (lawGiven γ₁ α₁ β₁ a b) (lawGiven γ₂ α₂ β₂ a b) x := fun x hx => by
    rw [distGap, dist_zero hα₂ hβ₂ h (Or.inl hx), sub_zero]; exact cdf_nonneg _ x
  have sup : ∀ k, TurnsFrom (-1) (k + 1) (distGap (lawGiven γ₁ α₁ β₁ a b) (lawGiven γ₂ α₂ β₂ a b)) univ →
      TurnsFrom 1 (k + 2) (distGap (lawGiven γ₁ α₁ β₁ a b) (lawGiven γ₂ α₂ β₂ a b)) (inside γ₂ a b) := fun k ⟨z, hz, q⟩ => by
    have z0 : γ₂ < z 0 := by
      by_contra r
      have := early _ (not_lt.mp r)
      have := (q 0 (by omega)).2
      simp only [pow_zero, mul_one] at this; linarith
    have zi : ∀ i < k + 1, γ₂ < z i := fun i hi => by
      rcases Nat.eq_zero_or_pos i with rfl | r
      · exact z0
      · exact z0.trans (hz 0 i r hi)
    have z1 : ∀ i < k + 1, z i ∈ inside γ₂ a b := fun i hi => by
      refine ⟨zi i hi, ha.trans (WithBot.coe_lt_coe.mpr (zi i hi)), not_le.mp fun r => ?_⟩
      have := (q i hi).2
      rw [distGap, dist_one hα₁ hβ₁ h' r, dist_one hα₂ hβ₂ h r, sub_self, mul_zero] at this
      exact lt_irrefl _ this
    have c := (distGap_cont (law_continuous hα₁ hβ₁ h') (law_continuous hα₂ hβ₂ h)).tendsto γ₂
    obtain ⟨x, x1, x2⟩ := (((c.mono_left nhdsWithin_le_nhds).eventually (lt_mem_nhds at2)).and (Ioo_mem_nhdsGT z0)).exists
    exact turns_cons (σ := 1) hz (fun i hi => ⟨z1 i hi, by simpa using (q i hi).2⟩)
      ⟨x2.1, ha.trans (WithBot.coe_lt_coe.mpr x2.1), (WithTop.coe_lt_coe.mpr x2.2).trans (z1 0 (by omega)).2.2⟩ (by rw [one_mul]; exact x1) fun _ => x2.2
  have four : TurnsFrom 1 4 (distGap (lawGiven γ₁ α₁ β₁ a b) (lawGiven γ₂ α₂ β₂ a b)) (inside γ₂ a b) := by
    rcases takesTurns_iff.mp t with q | q
    · exact sup 2 q.drop
    · exact (sup 3 q).take (by norm_num)
  obtain ⟨r, r0, hr, tr⟩ := right_end (a := a) (b := b) hα₁ hβ₁ hα₂ hβ₂ hγ.le h
  have s := dens_to_N hα₁ hβ₁ hα₂ hβ₂ hγ.le h (slope_turns_right inside_connected (fun x hx => distGap_slope hα₁ hβ₁ hα₂ hβ₂ hγ.le h hx) hr tr four)
  rwa [neg_neg] at s

/-- So the shapes are below 1, and that of the earlier is the lower. -/
lemma later_start (hα₁ : 0 < α₁) (hβ₁ : 0 < β₁) (hα₂ : 0 < α₂) (hβ₂ : 0 < β₂) (hγ : γ₁ < γ₂) (h : Sees γ₂ a b) (ha : a < (γ₂ : WithBot ℝ))
    (hs : SameMoments γ₁ α₁ β₁ γ₂ α₂ β₂ a b) : β₁ < β₂ ∧ β₂ < 1 :=
  (N_three_turns hγ (rpow_pos_of_pos hα₂ (-β₂)) hβ₁ hβ₂).2 (later_turns hα₁ hβ₁ hα₂ hβ₂ hγ h ha hs)

/-- **Theorem 3, part 2**. Two Weibulls that are not the same and have the same mean, mean square and mean cube given the window both have the shape 1, the same scale and offsets of no more than its
start; or both shapes are below 1 and the offsets are not the same. (And the shape of the one with the earlier offset is then the lower.) -/
theorem both_below_one (hα₁ : 0 < α₁) (hβ₁ : 0 < β₁) (hα₂ : 0 < α₂) (hβ₂ : 0 < β₂) (hγ : γ₁ ≤ γ₂) (hb : (γ₂ : WithTop ℝ) < b) (hab : (span a b).Nonempty)
    (hs : SameMoments γ₁ α₁ β₁ γ₂ α₂ β₂ a b) (hne : (γ₁, α₁, β₁) ≠ (γ₂, α₂, β₂)) :
    (((β₁ = 1 ∧ β₂ = 1) ∧ α₁ = α₂) ∧ (γ₂ : WithBot ℝ) ≤ a) ∨ ((β₁ < 1 ∧ β₂ < 1) ∧ γ₁ < γ₂) ∧ β₁ < β₂ := by
  rcases le_or_gt (γ₂ : WithBot ℝ) a with ha | ha
  · exact Or.inl ⟨both_before hα₁ hβ₁ hα₂ hβ₂ hγ hb hab hs hne ha, ha⟩
  · rcases hγ.eq_or_lt with q | q
    · obtain ⟨⟨e1, e2⟩, -⟩ := same_law_same_weibull hα₁ hβ₁ hα₂ hβ₂ hγ ⟨hb, hab⟩ (same_start_same_law hα₁ hβ₁ hα₂ hβ₂ hγ ⟨hb, hab⟩ hs (Or.inl q))
      exact absurd (by rw [e1, e2, q]) hne
    · obtain ⟨k1, k2⟩ := later_start hα₁ hβ₁ hα₂ hβ₂ q ⟨hb, hab⟩ ha hs
      exact Or.inr ⟨⟨⟨k1.trans k2, k2⟩, q⟩, k1⟩

/-! ## No end -/

/-- The slope of `γ + α s ^ t`, up to a factor. -/
lemma place_power_slope {γ α t s : ℝ} (hs : 0 < s) : HasDerivAt (fun s => γ + α * s ^ t) (α * t * s ^ (t - 1)) s := by
  have := ((hasDerivAt_rpow_const (p := t) (Or.inl hs.ne')).const_mul α).const_add γ
  exact this.congr_deriv (by ring)

/-- Two whole Weibulls: their ages by the same hazard take turns at three points at most. -/
lemma whole_turns (hα₂ : 0 < α₂) {t₁ t₂ : ℝ} (h2 : 0 < t₂) {σ : ℝ} :
    ¬TurnsFrom σ 4 (fun s => (γ₁ + α₁ * s ^ t₁) - (γ₂ + α₂ * s ^ t₂)) (Ioi 0) := fun h => by
  have d := slope_turns (I := Ioi 0) ordConnected_Ioi (fun s (hs : 0 < s) => (place_power_slope (γ := γ₁) (α := α₁) (t := t₁) hs).sub (place_power_slope (γ := γ₂) (α := α₂) (t := t₂) hs)) h
  have e : TurnsFrom (-σ) 3 (fun s : ℝ => α₁ * t₁ - α₂ * t₂ * s ^ (t₂ - t₁)) (Ioi 0) := d.congr_sign fun s hs τ q => by
    have p := rpow_pos_of_pos (show (0 : ℝ) < s from hs) (t₁ - 1)
    have : s ^ (t₂ - 1) = s ^ (t₁ - 1) * s ^ (t₂ - t₁) := by rw [← rpow_add hs]; congr 1; ring
    rw [this] at q
    refine pos_of_mul_pos_left (b := s ^ (t₁ - 1)) ?_ p.le
    linarith
  refine one_way_turns ?_ e
  rcases le_total t₁ t₂ with q | q
  · exact Or.inr fun x hx y _ hxy => sub_le_sub_left (mul_le_mul_of_nonneg_left (rpow_le_rpow (le_of_lt hx) hxy (by linarith)) (by positivity)) _
  · exact Or.inl fun x hx y _ hxy => sub_le_sub_left (mul_le_mul_of_nonneg_left (rpow_le_rpow_of_nonpos hx hxy (by linarith)) (by positivity)) _

lemma place_whole {γ α β : ℝ} {a : WithBot ℝ} (ha : a ≤ (γ : WithBot ℝ)) (hα : 0 < α) (hβ : 0 < β) (s : ℝ) : place γ α β a ⊤ s = γ + α * s ^ (1 / β) := by
  have := hazardAt_le (γ := γ) hα hβ ha
  rw [hazard_before le_rfl] at this
  rw [place_endless, le_antisymm this (hazardAt_nonneg hα hβ), zero_add]

/-- **Theorem 3, part 3**. In a window without an end, of two Weibulls that are not the same and have the same mean, mean square and mean cube given the window one starts before the window. -/
theorem earlier_before_window (hα₁ : 0 < α₁) (hβ₁ : 0 < β₁) (hα₂ : 0 < α₂) (hβ₂ : 0 < β₂) (hγ : γ₁ ≤ γ₂) (hs : SameMoments γ₁ α₁ β₁ γ₂ α₂ β₂ a ⊤)
    (hne : (γ₁, α₁, β₁) ≠ (γ₂, α₂, β₂)) : (γ₁ : WithBot ℝ) < a := by
  by_contra ha
  have ha := not_lt.mp ha
  have ha2 : a ≤ (γ₂ : WithBot ℝ) := ha.trans (WithBot.coe_le_coe.mpr hγ)
  have hab : (span a ⊤).Nonempty := ⟨γ₁ + 1, ha.trans_lt (WithBot.coe_lt_coe.mpr (lt_add_one γ₁)), le_top⟩
  have h2 : Sees γ₂ a ⊤ := ⟨WithTop.coe_lt_top _, hab⟩
  have h1 := sees_earlier hγ h2
  rcases both_below_one hα₁ hβ₁ hα₂ hβ₂ hγ (WithTop.coe_lt_top _) hab hs hne with ⟨⟨⟨e1, e2⟩, e3⟩, k⟩ | ⟨⟨-, k⟩, -⟩
  · have : γ₂ ≤ γ₁ := WithBot.coe_le_coe.mp (k.trans ha)
    exact hne (by rw [e1, e2, e3, le_antisymm hγ this])
  · have hn : cdf (lawGiven γ₁ α₁ β₁ a ⊤) ≠ cdf (lawGiven γ₂ α₂ β₂ a ⊤) := fun e => by
      have := (same_law_same_weibull hα₁ hβ₁ hα₂ hβ₂ hγ h2 e)
      rcases this.2 with q | q
      · exact k.ne q
      · have k1 := dist_pos hα₁ hβ₁ h1 k (ha.trans_lt (WithBot.coe_lt_coe.mpr k))
        rw [e, dist_zero hα₂ hβ₂ h2 (Or.inl le_rfl)] at k1
        exact lt_irrefl _ k1
    have t := four_turns hα₁ hβ₁ hα₂ hβ₂ h1 h2 hs hn
    have q : ∀ σ : ℝ, ¬TurnsFrom σ 4 (distGap (lawGiven γ₁ α₁ β₁ a ⊤) (lawGiven γ₂ α₂ β₂ a ⊤)) univ := fun σ q => by
      rw [law_by_exponential hα₁ hβ₁ h1, law_by_exponential hα₂ hβ₂ h2] at q
      have := places_turn (place_meas _ _ _ _ _) (place_meas _ _ _ _ _) (fun s hs s' _ l => place_strict hα₁ hβ₁ h1 (le_of_lt hs) l)
        (fun s hs s' _ l => place_strict hα₂ hβ₂ h2 (le_of_lt hs) l) q
      simp only [place_whole ha hα₁ hβ₁, place_whole ha2 hα₂ hβ₂] at this
      exact whole_turns hα₂ (one_div_pos.mpr hβ₂) this
    rcases takesTurns_iff.mp t with r | r
    exacts [q _ r, q _ r]

end Two

/-- **An Exponential with an offset of no more than `a`** has the same law given the window whatever the offset is. -/
theorem law_of_exponential {γ γ' α a : ℝ} {b : WithTop ℝ} (hα : 0 < α) (h : (a : WithTop ℝ) < b) (h1 : γ ≤ a) (h2 : γ' ≤ a) : lawGiven γ α 1 a b = lawGiven γ' α 1 a b := by
  have ne : (span (a : WithBot ℝ) b).Nonempty := by
    obtain ⟨d, d1, d2⟩ := exists_between h
    lift d to ℝ using (d2.trans_le le_top).ne
    exact ⟨d, WithBot.coe_lt_coe.mpr (WithTop.coe_lt_coe.mp d1), d2.le⟩
  have s1 : Sees γ a b := ⟨(WithTop.coe_le_coe.mpr h1).trans_lt h, ne⟩
  have s2 : Sees γ' a b := ⟨(WithTop.coe_le_coe.mpr h2).trans_lt h, ne⟩
  have p1 := law_is_probability hα one_pos s1
  have p2 := law_is_probability hα one_pos s2
  have e : ∀ g ≤ a, ∀ x, a ≤ x → hazard g α 1 x - hazardAt g α 1 a = (x - a) / α := fun g hg x hx => by
    change hazard g α 1 x - hazard g α 1 a = _
    rw [hazard_max one_pos, hazard_max one_pos, rpow_one, rpow_one, max_eq_left (by linarith), max_eq_left (by linarith)]; ring
  have c : chanceIn γ α 1 a b = chanceIn γ' α 1 a b := by
    induction b using WithTop.recTopCoe with
    | top => rfl
    | coe b =>
      have := (WithTop.coe_lt_coe.mp h).le
      change 1 - exp (-(hazard γ α 1 b - hazardAt γ α 1 a)) = 1 - exp (-(hazard γ' α 1 b - hazardAt γ' α 1 a))
      rw [e γ h1 b this, e γ' h2 b this]
  refine Measure.eq_of_cdf _ _ (StieltjesFunction.ext fun x => ?_)
  rw [dist_given hα one_pos s1, dist_given hα one_pos s2]
  split_ifs with k1 k2
  · rfl
  · rfl
  · have : a ≤ x := WithBot.coe_le_coe.mp (not_lt.mp k1)
    rw [distGiven, distGiven, c, e γ h1 x this, e γ' h2 x this]

/-! ## The answers of a sample -/

/-- Ages seen through windows: unit `i` failed at the age `x i` and was seen through the window `(a i, b i]`, with `-∞ ≤ a i < x i ≤ b i ≤ ∞`; `n i` is how many such units there are, or any weight
above 0. -/
structure AgesThroughWindows (ι : Type*) where
  x : ι → ℝ
  n : ι → ℝ
  a : ι → WithBot ℝ
  b : ι → WithTop ℝ
  after : ∀ i, a i < x i
  before : ∀ i, (x i : WithTop ℝ) ≤ b i
  weight : ∀ i, 0 < n i

section Answers

variable {ι : Type*} [Fintype ι]

/-- The sum of the `k`th powers of the ages. -/
noncomputable def AgesThroughWindows.total (D : AgesThroughWindows ι) (k : ℕ) : ℝ := ∑ i, D.n i * D.x i ^ k

/-- The sum of `E_i X ^ k` for the Weibull with the offset `γ`, the scale `α` and the shape `β`. -/
noncomputable def AgesThroughWindows.expected (D : AgesThroughWindows ι) (γ α β : ℝ) (k : ℕ) : ℝ := ∑ i, D.n i * momentGiven γ α β k (D.a i) (D.b i)

/-- A member: an offset before the first failure, a scale and a shape above 0. -/
def AgesThroughWindows.Member (D : AgesThroughWindows ι) (γ α β : ℝ) : Prop := (∀ i, γ < D.x i) ∧ 0 < α ∧ 0 < β

/-- An answer: a member with the three sums. -/
def AgesThroughWindows.Answer (D : AgesThroughWindows ι) (γ α β : ℝ) : Prop := D.Member γ α β ∧ ∀ k : ℕ, 1 ≤ k → k ≤ 3 → D.total k = D.expected γ α β k

/-- One window for all units. -/
def AgesThroughWindows.OneWindow (D : AgesThroughWindows ι) (a : WithBot ℝ) (b : WithTop ℝ) : Prop := ∀ i, D.a i = a ∧ D.b i = b

variable (D : AgesThroughWindows ι) {a : WithBot ℝ} {b : WithTop ℝ} {γ α β γ' α' β' : ℝ}

lemma AgesThroughWindows.sees (h : ∀ i, γ < D.x i) (i : ι) : Sees γ (D.a i) (D.b i) := sees_of_age (D.after i) (D.before i) (h i)

variable [Nonempty ι]

lemma number_pos : 0 < ∑ i, D.n i := Finset.sum_pos (fun i _ => D.weight i) Finset.univ_nonempty

/-- With one window the sum is that of one moment. -/
lemma expected_one (hw : D.OneWindow a b) (k : ℕ) : D.expected γ α β k = (∑ i, D.n i) * momentGiven γ α β k a b := by
  rw [AgesThroughWindows.expected, Finset.sum_mul]
  exact Finset.sum_congr rfl fun i _ => by rw [(hw i).1, (hw i).2]

lemma sees_one (hw : D.OneWindow a b) (h : ∀ i, γ < D.x i) : Sees γ a b := by
  obtain ⟨i⟩ := ‹Nonempty ι›
  have := D.sees h i
  rwa [(hw i).1, (hw i).2] at this

lemma answers_same (hw : D.OneWindow a b) (h : D.Answer γ α β) (h' : D.Answer γ' α' β') : SameMoments γ α β γ' α' β' a b := fun k k1 k3 => by
  have := (h.2 k k1 k3).symm.trans (h'.2 k k1 k3)
  rw [expected_one D hw, expected_one D hw] at this
  exact mul_left_cancel₀ (number_pos D).ne' this

/-- Two answers that are not the same, in either order. -/
lemma two_answers (hw : D.OneWindow a b) (h : D.Answer γ α β) (h' : D.Answer γ' α' β') (hne : (γ, α, β) ≠ (γ', α', β')) :
    (((β = 1 ∧ β' = 1) ∧ α = α') ∧ (γ : WithBot ℝ) ≤ a ∧ (γ' : WithBot ℝ) ≤ a) ∨ (β < 1 ∧ β' < 1) ∧ γ ≠ γ' := by
  have s1 := sees_one D hw h.1.1
  have s2 := sees_one D hw h'.1.1
  rcases le_total γ γ' with q | q
  · rcases both_below_one h.1.2.1 h.1.2.2 h'.1.2.1 h'.1.2.2 q s2.1 s2.2 (answers_same D hw h h') hne with ⟨k1, k2⟩ | ⟨⟨k1, k2⟩, -⟩
    · exact Or.inl ⟨k1, (WithBot.coe_le_coe.mpr q).trans k2, k2⟩
    · exact Or.inr ⟨k1, k2.ne⟩
  · rcases both_below_one h'.1.2.1 h'.1.2.2 h.1.2.1 h.1.2.2 q s1.1 s1.2 (answers_same D hw h' h) hne.symm with ⟨⟨⟨k1, k1'⟩, k1''⟩, k2⟩ | ⟨⟨⟨k1, k1'⟩, k2⟩, -⟩
    · exact Or.inl ⟨⟨⟨k1', k1⟩, k1''.symm⟩, k2, (WithBot.coe_le_coe.mpr q).trans k2⟩
    · exact Or.inr ⟨⟨k1', k1⟩, k2.ne'⟩

/-- **Theorem 3, the answers**: with one window for all units an answer whose shape is above 1, or is 1 with an offset after the start of the window, is the only one. -/
theorem high_shape_only (hw : D.OneWindow a b) (h : D.Answer γ α β) (hh : 1 < β ∨ β = 1 ∧ a < (γ : WithBot ℝ)) : ∀ γ' α' β', D.Answer γ' α' β' → (γ', α', β') = (γ, α, β) := by
  intro γ' α' β' h'
  by_contra q
  rcases two_answers D hw h h' (Ne.symm q) with ⟨⟨⟨k, -⟩, -⟩, k2, -⟩ | ⟨⟨k, -⟩, -⟩
  · rcases hh with r | r
    · linarith
    · exact absurd r.2 (not_lt.mpr k2)
  · rcases hh with r | r <;> linarith [r]

/-- **Theorem 3, the answers**: if one has the shape 1 and an offset of no more than the start of the window, the answers are all the Weibulls with this shape and scale and such an offset. -/
theorem exponential_answers (hw : D.OneWindow a b) (h : D.Answer γ α 1) (ha : (γ : WithBot ℝ) ≤ a) :
    ∀ γ' α' β', D.Answer γ' α' β' ↔ (β' = 1 ∧ α' = α) ∧ (γ' : WithBot ℝ) ≤ a := by
  intro γ' α' β'
  constructor
  · intro h'
    by_cases q : (γ, α, (1 : ℝ)) = (γ', α', β')
    · simp only [Prod.mk.injEq] at q
      obtain ⟨rfl, rfl, rfl⟩ := q
      exact ⟨⟨rfl, rfl⟩, ha⟩
    · rcases two_answers D hw h h' q with ⟨⟨⟨-, k⟩, k1⟩, -, k2⟩ | ⟨⟨k, -⟩, -⟩
      · exact ⟨⟨k, k1.symm⟩, k2⟩
      · exact absurd k (lt_irrefl 1)
  · rintro ⟨⟨rfl, rfl⟩, h2⟩
    have mem : ∀ i, γ' < D.x i := fun i => WithBot.coe_lt_coe.mp (h2.trans_lt ((hw i).1 ▸ D.after i))
    have s1 := sees_one D hw h.1.1
    have s2 := sees_one D hw mem
    refine ⟨⟨mem, h.1.2⟩, fun k k1 k3 => ?_⟩
    rw [h.2 k k1 k3, expected_one D hw, expected_one D hw]
    induction a using WithBot.recBotCoe with
    | bot => exact absurd h2 (not_le.mpr (WithBot.bot_lt_coe γ'))
    | coe a =>
      obtain ⟨y, hy⟩ := s1.2
      have hab : (a : WithTop ℝ) < b := (WithTop.coe_lt_coe.mpr (WithBot.coe_lt_coe.mp hy.1)).trans_le hy.2
      rw [moment_is_of_law h.1.2.1 one_pos s1, moment_is_of_law h.1.2.1 one_pos s2, law_of_exponential h.1.2.1 hab (WithBot.coe_le_coe.mp ha) (WithBot.coe_le_coe.mp h2)]

/-- **Theorem 3, the answers**: if there are neither, which is to say that no answer has a shape of 1 or more, there is at most one with an offset of no more than the start of the window; and with a
window without an end at most one with a larger offset. -/
theorem low_shapes_two (hw : D.OneWindow a b) (hn : ∀ γ α β, D.Answer γ α β → β < 1) (h : D.Answer γ α β) (h' : D.Answer γ' α' β') :
    ((γ : WithBot ℝ) ≤ a → (γ' : WithBot ℝ) ≤ a → (γ, α, β) = (γ', α', β')) ∧ (b = ⊤ → a < (γ : WithBot ℝ) → a < (γ' : WithBot ℝ) → (γ, α, β) = (γ', α', β')) := by
  have l := hn _ _ _ h
  have l' := hn _ _ _ h'
  have s1 := sees_one D hw h.1.1
  have s2 := sees_one D hw h'.1.1
  refine ⟨fun k k' => ?_, fun hb k k' => ?_⟩
  · by_contra q
    rcases le_total γ γ' with r | r
    · have := (both_before h.1.2.1 h.1.2.2 h'.1.2.1 h'.1.2.2 r s2.1 s2.2 (answers_same D hw h h') q k').1.1; linarith
    · have := (both_before h'.1.2.1 h'.1.2.2 h.1.2.1 h.1.2.2 r s1.1 s1.2 (answers_same D hw h' h) (Ne.symm q) k).1.1; linarith
  · subst hb
    by_contra q
    rcases le_total γ γ' with r | r
    · exact absurd (earlier_before_window h.1.2.1 h.1.2.2 h'.1.2.1 h'.1.2.2 r (answers_same D hw h h') q) (not_lt.mpr k.le)
    · exact absurd (earlier_before_window h'.1.2.1 h'.1.2.2 h.1.2.1 h.1.2.2 r (answers_same D hw h' h) (Ne.symm q)) (not_lt.mpr k'.le)

end Answers

end Surpyval.MeasureOffsetMomentsWindow

#print axioms Surpyval.MeasureOffsetMomentsWindow.both_before
#print axioms Surpyval.MeasureOffsetMomentsWindow.both_below_one
#print axioms Surpyval.MeasureOffsetMomentsWindow.earlier_before_window
#print axioms Surpyval.MeasureOffsetMomentsWindow.law_of_exponential
#print axioms Surpyval.MeasureOffsetMomentsWindow.high_shape_only
#print axioms Surpyval.MeasureOffsetMomentsWindow.exponential_answers
#print axioms Surpyval.MeasureOffsetMomentsWindow.low_shapes_two
