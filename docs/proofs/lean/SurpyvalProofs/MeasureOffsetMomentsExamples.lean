import SurpyvalProofs.MeasureOffsetMomentsEntry
import SurpyvalProofs.MeasureOffsetMomentsAlong

/-!
# The moments of an offset Weibull through windows: that the conditions can be met

Examples for the theorems of `docs/proofs/moments_offset_windows.rst`.

* Theorem 1: `two_turns_met`, `three_turns_met` and `four_turns_met`. Theorem 2: `low_first_met` and `high_first_met` (both kinds of three turns).
* Theorem 3: `exponentials_same` (part 1), and `low_partner` (parts 2 and 3): with each Weibull with a shape below 1 and an offset before the entry `a` goes one that starts later and has the same
  three moments in `(a, ∞)`.
* `some_ages`: for each Weibull and all windows that it can be seen through there are ages, two for each window, for which it is an answer. So the theorems on answers speak of something for every
  shape; `only_answer_met` and `two_answers_met` are two cases.
* Theorem 4: `entry_low_met`, `entry_high_met`. Theorem 5: `between_met`.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.MeasureOffsetMomentsExamples

open MeasureOffsetMomentsTurns MeasureOffsetMomentsSlopes MeasureOffsetMomentsLaw MeasureOffsetMomentsPlace MeasureOffsetMomentsSkew MeasureOffsetMomentsCurves MeasureOffsetMomentsLimits
  MeasureOffsetMomentsRange MeasureOffsetMomentsWindow MeasureOffsetMomentsEntry MeasureOffsetMomentsAlong

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## Theorem 1 -/

lemma map_cont {Q : ℝ → ℝ} (h : Rising Q) : Continuous (cdf (expo.map Q)) := by
  have := map_probability h.meas
  exact cdf_of_no_atoms _ fun x => square_below.atom h x

/-- **Theorem 1, part 1, can be met**: two laws with the same mean and a difference that takes turns at two points and no more, from above 0. -/
theorem two_turns_met : ∃ μ ν : Measure ℝ, IsProbabilityMeasure μ ∧ IsProbabilityMeasure ν ∧ Continuous (cdf μ) ∧ Continuous (cdf ν) ∧ Integrable (fun x : ℝ => x ^ 3) μ ∧
    Integrable (fun x : ℝ => x ^ 3) ν ∧ ∫ x, x ∂μ = ∫ x, x ∂ν ∧ ¬TakesTurns 3 (distGap μ ν) univ ∧ TurnsFrom 1 2 (distGap μ ν) univ := by
  have c1 := power_curve one_pos
  have c2 := power_curve two_pos
  have m1 := inv_pos.mpr (c1.mean_pos (power_pow one_pos 2))
  have m2 := inv_pos.mpr (c2.mean_pos (power_pow two_pos 2))
  have d1 := c1.times m1
  have d2 := c2.times m2
  have i1 : Integrable (fun s => ((mom (power 1) 1)⁻¹ * power 1 s) ^ 3) expo := by simp only [mul_pow]; exact (power_pow one_pos 3).const_mul _
  have i2 : Integrable (fun s => ((mom (power 2) 1)⁻¹ * power 2 s) ^ 3) expo := by simp only [mul_pow]; exact (power_pow two_pos 3).const_mul _
  have p1 := map_probability d1.meas
  have p2 := map_probability d2.meas
  have j1 := (map_finite d1.meas).mpr i1
  have j2 := (map_finite d2.meas).mpr i2
  have e : ∫ x, x ∂expo.map (fun s => (mom (power 2) 1)⁻¹ * power 2 s) = ∫ x, x ∂expo.map (fun s => (mom (power 1) 1)⁻¹ * power 1 s) := by
    have a := map_moment d1.meas 1
    have b := map_moment d2.meas 1
    simp only [pow_one] at a b
    rw [a, b, mom_times, mom_times, pow_one, pow_one, inv_mul_cancel₀ (inv_pos.mp m1).ne', inv_mul_cancel₀ (inv_pos.mp m2).ne']
  have no : ∀ σ : ℝ, 0 < σ → ¬TurnsFrom (-σ) 2 (distGap (expo.map fun s => (mom (power 2) 1)⁻¹ * power 2 s) (expo.map fun s => (mom (power 1) 1)⁻¹ * power 1 s)) univ := fun σ hσ q => by
    have q := d2.turns d1 (places_turn d2.meas d1.meas d2.rising.mono d1.rising.mono q)
    obtain ⟨z, -, h⟩ := q
    obtain ⟨z0, h⟩ := h 0 (by norm_num)
    have z0 : 0 < z 0 := z0
    have h : 0 < -(- -σ) * (-1) ^ 0 * ((2 - 1) / z 0 - (1 - 1) / z 0) := h
    have : 0 < 1 / z 0 := by positivity
    rw [pow_zero, neg_neg, sub_self, zero_div, sub_zero, show (2 : ℝ) - 1 = 1 by norm_num] at h
    nlinarith
  have ne : cdf (expo.map fun s => (mom (power 2) 1)⁻¹ * power 2 s) ≠ cdf (expo.map fun s => (mom (power 1) 1)⁻¹ * power 1 s) := fun q => by
    have := d2.same d1 (same_law_same_place d2.rising d1.rising q) one_pos
    norm_num at this
  have T := (same_mean_turns (map_cont d2.rising) (map_cont d1.rising) ne j2 j1 e).1
  refine ⟨_, _, p2, p1, map_cont d2.rising, map_cont d1.rising, j2, j1, e, fun q => ?_, (takesTurns_iff.mp T).resolve_right (no 1 one_pos)⟩
  rcases takesTurns_iff.mp q with q | q
  · exact no 1 one_pos q.drop
  · exact no 1 one_pos (q.take (by norm_num))

/-- **Theorem 1, part 2, can be met**: two laws with the same mean and mean square and a difference that takes turns at three points and no more, from above 0. -/
theorem three_turns_met : ∃ μ ν : Measure ℝ, IsProbabilityMeasure μ ∧ IsProbabilityMeasure ν ∧ Continuous (cdf μ) ∧ Continuous (cdf ν) ∧ Integrable (fun x : ℝ => x ^ 3) μ ∧
    Integrable (fun x : ℝ => x ^ 3) ν ∧ ∫ x, x ∂μ = ∫ x, x ∂ν ∧ ∫ x, x ^ 2 ∂μ = ∫ x, x ^ 2 ∂ν ∧ ¬TakesTurns 4 (distGap μ ν) univ ∧ TurnsFrom 1 3 (distGap μ ν) univ := by
  have c1 := power_curve one_pos
  have c2 := power_curve two_pos
  obtain ⟨r1, i1, a1, b1, -⟩ := unit_rising c1.rising (power_pow one_pos 3)
  obtain ⟨r2, i2, a2, b2, -⟩ := unit_rising c2.rising (power_pow two_pos 3)
  have v1 := inv_pos.mpr (sqrt_pos.mpr (rising_var c1.rising (power_pow one_pos 2)))
  have v2 := inv_pos.mpr (sqrt_pos.mpr (rising_var c2.rising (power_pow two_pos 2)))
  have p1 := map_probability r1.meas
  have p2 := map_probability r2.meas
  have j1 := (map_finite r1.meas).mpr i1
  have j2 := (map_finite r2.meas).mpr i2
  have far : ∀ᶠ s in atTop, unit (power 1) s < unit (power 2) s := by
    refine far_out (p := 3 / 2) c2.rising (power_pow two_pos 3) (by norm_num) ?_ ?_
    · refine (tendsto_rpow_neg_atTop (show (0 : ℝ) < 1 / 2 by norm_num)).congr' ?_
      filter_upwards [eventually_gt_atTop 0] with s hs
      rw [power, ← rpow_sub hs]; norm_num
    · refine (tendsto_rpow_atTop (show (0 : ℝ) < 1 / 2 by norm_num)).congr' ?_
      filter_upwards [eventually_gt_atTop 0] with s hs
      rw [power, ← rpow_sub hs]; norm_num
  have four : ∀ σ : ℝ, ¬TurnsFrom σ 4 (fun s => unit (power 1) s - unit (power 2) s) (Ioi 0) := fun σ q => by
    obtain ⟨q₁, q₂, H⟩ := (c1.times v1).sub_slopes (c2.times v2)
    have H' : Slopes (unit (power 1)) (unit (power 2)) q₁ q₂ fun s => (1 - 1) / s - (2 - 1) / s :=
      ⟨fun s hs => (H.d1 s hs).const_add _, fun s hs => (H.d2 s hs).const_add _, H.p1, H.p2, H.ratio⟩
    obtain ⟨z, -, hz⟩ := slopes_plain (k := 2) H' q
    obtain ⟨z0, h0⟩ := hz 0 (by norm_num)
    obtain ⟨z1, h1⟩ := hz 1 (by norm_num)
    have z0 : 0 < z 0 := z0
    have z1 : 0 < z 1 := z1
    have h0 : 0 < σ * (-1) ^ 0 * ((1 - 1) / z 0 - (2 - 1) / z 0) := h0
    have h1 : 0 < σ * (-1) ^ 1 * ((1 - 1) / z 1 - (2 - 1) / z 1) := h1
    have u0 : 0 < 1 / z 0 := by positivity
    have u1 : 0 < 1 / z 1 := by positivity
    norm_num at h0 h1
    simp only [one_div] at u0 u1
    have s1 : σ < 0 := by by_contra k; have := mul_nonneg (not_lt.mp k) u0.le; linarith
    have := mul_neg_of_neg_of_pos s1 u1
    linarith
  have e1 : ∫ x, x ∂expo.map (unit (power 1)) = ∫ x, x ∂expo.map (unit (power 2)) := by
    have a := map_moment r1.meas 1
    have b := map_moment r2.meas 1
    simp only [pow_one] at a b
    rw [a, b, a1, a2]
  have e2 : ∫ x, x ^ 2 ∂expo.map (unit (power 1)) = ∫ x, x ^ 2 ∂expo.map (unit (power 2)) := by rw [map_moment r1.meas, map_moment r2.meas, b1, b2]
  have ne : cdf (expo.map (unit (power 1))) ≠ cdf (expo.map (unit (power 2))) := fun q => by
    obtain ⟨s, h1, h2⟩ := (far.and (eventually_gt_atTop 0)).exists
    exact h1.ne (same_law_same_place r1 r2 q s h2)
  have go : ∀ {σ : ℝ} {k : ℕ}, TurnsFrom σ k (distGap (expo.map (unit (power 1))) (expo.map (unit (power 2)))) univ →
      TurnsFrom (-σ) k (fun s => unit (power 1) s - unit (power 2) s) (Ioi 0) := fun q => places_turn r1.meas r2.meas r1.mono r2.mono q
  have T := (same_square_turns (map_cont r1) (map_cont r2) ne j1 j2 e1 e2).1
  refine ⟨_, _, p1, p2, map_cont r1, map_cont r2, j1, j2, e1, e2, fun q => ?_, (takesTurns_iff.mp T).resolve_right fun q => ?_⟩
  · rcases takesTurns_iff.mp q with q | q <;> exact four _ (go q)
  · obtain ⟨z, hz, h⟩ := go q
    obtain ⟨s, h1, h2⟩ := (far.and (eventually_gt_atTop (z 2))).exists
    refine four (- -1) (turns_snoc hz h (x := s) (lt_trans (mem_Ioi.mp (h 2 (by norm_num)).1) h2) (by norm_num; linarith) fun i hi => ?_)
    interval_cases i
    · exact (hz 0 2 (by norm_num) (by norm_num)).trans h2
    · exact (hz 1 2 (by norm_num) (by norm_num)).trans h2
    · exact h2

/-! ## Theorem 3 -/

/-- **Theorem 3, part 1, can be met**: Exponentials with different offsets before the window and the same three moments in it. -/
theorem exponentials_same (a : ℝ) {b : WithTop ℝ} (h : (a : WithTop ℝ) < b) : SameMoments (a - 1) 1 1 a 1 1 a b ∧ ((a - 1, (1 : ℝ), (1 : ℝ)) ≠ (a, 1, 1)) := by
  have ne : (span (a : WithBot ℝ) b).Nonempty := by
    obtain ⟨d, d1, d2⟩ := exists_between h
    lift d to ℝ using (d2.trans_le le_top).ne
    exact ⟨d, WithBot.coe_lt_coe.mpr (WithTop.coe_lt_coe.mp d1), d2.le⟩
  refine ⟨fun k _ _ => ?_, fun q => by simp only [Prod.mk.injEq] at q; linarith [q.1]⟩
  rw [moment_is_of_law one_pos one_pos ⟨(WithTop.coe_lt_coe.mpr (sub_one_lt a)).trans h, ne⟩, moment_is_of_law one_pos one_pos ⟨h, ne⟩,
    law_of_exponential one_pos h (by linarith) le_rfl]

/-- The mean is after the window's start and the variance is above 0. -/
lemma three_numbers {γ α β : ℝ} (a : ℝ) (hα : 0 < α) (hβ : 0 < β) : a < meanOf (lawGiven γ α β a ⊤) ∧ 0 < varOf (lawGiven γ α β a ⊤) := by
  rcases lt_or_ge γ a with h | h
  · have A : 0 < a - γ := by linarith
    have w0 : 0 < (α / (a - γ)) ^ β := rpow_pos_of_pos (div_pos hα A) _
    have C := bend_curve w0 (one_div_pos.mpr hβ)
    obtain ⟨e1, e2, -⟩ := line_numbers C (bend_pow w0 (one_div_pos.mpr hβ) 3) a A
    have M := C.mean_pos (bend_pow w0 (one_div_pos.mpr hβ) 2)
    have V := rising_var C.rising (bend_pow w0 (one_div_pos.mpr hβ) 2)
    rw [before_law hα hβ h, e1, e2]
    exact ⟨by linarith [mul_pos A M], by positivity⟩
  · have C := power_curve (one_div_pos.mpr hβ)
    obtain ⟨e1, e2, -⟩ := line_numbers C (power_pow (one_div_pos.mpr hβ) 3) γ hα
    have M := C.mean_pos (power_pow (one_div_pos.mpr hβ) 2)
    have V := rising_var C.rising (power_pow (one_div_pos.mpr hβ) 2)
    rw [after_law hα hβ (WithBot.coe_le_coe.mpr h) (sees_entry γ a).2, e1, e2]
    exact ⟨by linarith [mul_pos hα M], by positivity⟩

/-- The spread of a Weibull with an offset before the entry is above 1 just if its shape is below 1, and the other way round. -/
lemma side_of_shape {γ α β a m v g : ℝ} (hm : a < m) (hv : 0 < v) (hα : 0 < α) (hβ : 0 < β) (hγ : γ < a) (h : HasThree γ α β a m v g) :
    (β < 1 → 1 < √v / (m - a)) ∧ (1 < β → √v / (m - a) < 1) := by
  have w0 : 0 < (α / (a - γ)) ^ β := rpow_pos_of_pos (div_pos hα (by linarith)) _
  obtain ⟨-, k, -⟩ := (entry_before_iff hm hv hα hβ hγ).mp h
  rw [← k]
  exact ⟨fun q => (spread_sides w0 (one_div_pos.mpr hβ)).2 ((one_lt_div hβ).mpr q), fun q => (spread_sides w0 (one_div_pos.mpr hβ)).1 ((div_lt_one hβ).mpr q)⟩

/-- **Theorem 3, parts 2 and 3, can be met**: with each Weibull with a shape below 1 and an offset before `a` goes one that starts after `a`, has the same mean, mean square and mean cube in `(a, ∞)`,
and a higher shape, also below 1. By Theorem 4. -/
theorem low_partner {γ α β a : ℝ} (hα : 0 < α) (hβ : 0 < β) (hγ : γ < a) (h1 : β < 1) :
    ∃ γ' α' β', a < γ' ∧ 0 < α' ∧ β < β' ∧ β' < 1 ∧ SameMoments γ α β γ' α' β' a ⊤ ∧ lawGiven γ α β a ⊤ ≠ lawGiven γ' α' β' a ⊤ := by
  obtain ⟨hm, hv⟩ := three_numbers (γ := γ) a hα hβ
  have h : HasThree γ α β a (meanOf (lawGiven γ α β a ⊤)) (varOf (lawGiven γ α β a ⊤)) (skewOf (lawGiven γ α β a ⊤)) := ⟨rfl, rfl, rfl⟩
  generalize meanOf (lawGiven γ α β a ⊤) = m at hm h
  generalize varOf (lawGiven γ α β a ⊤) = v at hv h
  generalize skewOf (lawGiven γ α β a ⊤) = g at h
  have hr := (side_of_shape hm hv hα hβ hγ h).1 h1
  obtain ⟨tr, ⟨t0, hW⟩, -⟩ := one_ratio (ratio_pos hm hv)
  have hg := ((entry_high hm hv hr t0 hW).2.1.mp ⟨γ, α, β, hγ, hα, hβ, h⟩).1
  obtain ⟨a1, -, a3⟩ := entry_after (g := g) hm hv t0 hW
  obtain ⟨γ', α', β', j1, j2, j3, h'⟩ := a1.mpr hg.le
  have ne : γ' ≠ a := fun q => hg.ne' ((a3 γ' α' β' j1 j2 j3 h').2.2.mp q)
  have j1 := lt_of_le_of_ne j1 ne.symm
  have s := same_three hα hβ j2 j3 hv h h'
  have sl := later_start hα hβ j2 j3 (hγ.trans j1) (sees_entry γ' a) (WithBot.coe_lt_coe.mpr j1) s
  refine ⟨γ', α', β', j1, j2, sl.1, sl.2, s, fun q => ?_⟩
  have p := dist_pos hα hβ (sees_entry γ a) (hγ.trans j1) (WithBot.coe_lt_coe.mpr j1)
  rw [q, dist_zero j2 j3 (sees_entry γ' a) (Or.inl le_rfl)] at p
  exact lt_irrefl _ p

/-- **Theorem 1, part 3, can be met**: two different laws with the same mean, mean square and mean cube. -/
theorem four_turns_met : ∃ μ ν : Measure ℝ, IsProbabilityMeasure μ ∧ IsProbabilityMeasure ν ∧ Continuous (cdf μ) ∧ Continuous (cdf ν) ∧ cdf μ ≠ cdf ν ∧ Integrable (fun x : ℝ => x ^ 3) μ ∧
    Integrable (fun x : ℝ => x ^ 3) ν ∧ ∫ x, x ∂μ = ∫ x, x ∂ν ∧ ∫ x, x ^ 2 ∂μ = ∫ x, x ^ 2 ∂ν ∧ ∫ x, x ^ 3 ∂μ = ∫ x, x ^ 3 ∂ν := by
  obtain ⟨γ', α', β', j1, j2, j3, j4, s, ne⟩ := low_partner (γ := -1) (α := 1) (β := 1 / 2) (a := 0) one_pos (by norm_num) (by norm_num) (by norm_num)
  have j3 : 0 < β' := by linarith
  have s1 := sees_entry (-1) 0
  have s2 := sees_entry γ' 0
  have half : (0 : ℝ) < 1 / 2 := by norm_num
  have p1 := law_is_probability one_pos half s1
  have p2 := law_is_probability j2 j3 s2
  have e : ∀ k : ℕ, 1 ≤ k → k ≤ 3 → ∫ x, x ^ k ∂lawGiven (-1) 1 (1 / 2) (0 : ℝ) ⊤ = ∫ x, x ^ k ∂lawGiven γ' α' β' (0 : ℝ) ⊤ := fun k k1 k3 => by
    rw [← moment_is_of_law one_pos half s1, ← moment_is_of_law j2 j3 s2, s k k1 k3]
  exact ⟨_, _, p1, p2, law_continuous one_pos half s1, law_continuous j2 j3 s2, fun q => ne (Measure.eq_of_cdf _ _ q), moment_finite one_pos half s1 3, moment_finite j2 j3 s2 3,
    by simpa using e 1 le_rfl (by norm_num), e 2 (by norm_num) (by norm_num), e 3 (by norm_num) le_rfl⟩

/-! ## Theorem 2 -/

/-- **Theorem 2, part 3, can be met** with both shapes below 1. -/
theorem low_first_met : ∃ γ₁ c₁ β₁ γ₂ c₂ β₂ : ℝ, γ₁ < γ₂ ∧ 0 < c₁ ∧ 0 < c₂ ∧ 0 < β₁ ∧ 0 < β₂ ∧ TurnsFrom 1 3 (N γ₁ c₁ β₁ γ₂ c₂ β₂) (Ioi γ₂) := by
  obtain ⟨γ', α', β', j1, j2, j3, -, s, -⟩ := low_partner (γ := -1) (α := 1) (β := 1 / 2) (a := 0) one_pos (by norm_num) (by norm_num) (by norm_num)
  have j3 : 0 < β' := by linarith
  have half : (0 : ℝ) < 1 / 2 := by norm_num
  exact ⟨-1, 1 ^ (-(1 / 2 : ℝ)), 1 / 2, γ', α' ^ (-β'), β', by linarith, by norm_num, rpow_pos_of_pos j2 _, half, j3,
    later_turns one_pos half j2 j3 (by linarith) (sees_entry γ' 0) (WithBot.coe_lt_coe.mpr j1) s⟩

/-- And with both above 1: here the shapes are 3 and 2. -/
theorem high_first_met : TurnsFrom (-1) 3 (N 0 (1 / 1000) 3 1 1 2) (Ioi 1) := by
  have e : ∀ x : ℝ, N 0 (1 / 1000) 3 1 1 2 x = 2 / x - 3 / 1000 * x ^ 2 - (1 / (x - 1) - 2 * (x - 1)) := fun x => by
    have p1 : x ^ (3 - 1 : ℝ) = x ^ 2 := by rw [show (3 - 1 : ℝ) = ((2 : ℕ) : ℝ) by norm_num, rpow_natCast]
    have p2 : (x - 1) ^ (2 - 1 : ℝ) = x - 1 := by rw [show (2 - 1 : ℝ) = 1 by norm_num, rpow_one]
    simp only [N, logSlope, sub_zero]
    rw [p1, p2]; norm_num
  refine ⟨fun i => if i = 0 then 11 / 10 else if i = 1 then 2 else 1000, steps_lt fun i hi => ?_, fun i hi => ?_⟩
  · have : i = 0 ∨ i = 1 := by omega
    rcases this with rfl | rfl <;> norm_num
  · interval_cases i <;> (simp only [e]; norm_num)

/-! ## Ages for which a Weibull is an answer -/

/-- Each law after `u` and up to `b` has two ages, with weights, that have its first three moments. -/
lemma two_ages_for {R : ℝ → ℝ} (h : Rising R) (i : Integrable (fun s => R s ^ 3) expo) :
    ∃ x₁ x₂ n₁ n₂ : ℝ, 0 < n₁ ∧ 0 < n₂ ∧ n₁ + n₂ = 1 ∧ (∀ k : ℕ, 1 ≤ k → k ≤ 3 → n₁ * x₁ ^ k + n₂ * x₂ ^ k = mom R k) ∧ (∀ c, (∀ s, 0 < s → c < R s) → c < x₁ ∧ c < x₂) ∧
      ∀ c, (∀ s, 0 < s → R s ≤ c) → x₁ ≤ c ∧ x₂ ≤ c := by
  have i1 := pow_lower h.meas (show 1 ≤ 3 by norm_num) i
  have i2 := pow_lower h.meas (show 2 ≤ 3 by norm_num) i
  have V := rising_var h i2
  set M₁ := mom R 1 with hM1
  set M₂ := mom R 2 with hM2
  set M₃ := mom R 3 with hM3
  set v := M₂ - M₁ ^ 2 with hv
  set t := (M₃ - 3 * M₁ * M₂ + 2 * M₁ ^ 3) / v with ht
  set d := √(t ^ 2 + 4 * v) with hd
  have d0 : 0 < d := sqrt_pos.mpr (by positivity)
  have d2 : d ^ 2 = t ^ 2 + 4 * v := sq_sqrt (by positivity)
  have l1 : |t| < d := by rw [← sqrt_sq_eq_abs]; exact sqrt_lt_sqrt (sq_nonneg t) (by linarith)
  obtain ⟨l2, l3⟩ := abs_lt.mp l1
  have tv : t * v = M₃ - 3 * M₁ * M₂ + 2 * M₁ ^ 3 := by rw [ht]; field_simp
  have n1 : 0 < (d + t) / (2 * d) := div_pos (by linarith) (by linarith)
  have n2 : 0 < (d - t) / (2 * d) := div_pos (by linarith) (by linarith)
  have sum : (d + t) / (2 * d) + (d - t) / (2 * d) = 1 := by field_simp; ring
  have mk : ∀ k : ℕ, 1 ≤ k → k ≤ 3 → (d + t) / (2 * d) * (M₁ + (t - d) / 2) ^ k + (d - t) / (2 * d) * (M₁ + (t + d) / 2) ^ k = mom R k := fun k k1 k3 => by
    have q1 : (d + t) / (2 * d) * ((t - d) / 2) + (d - t) / (2 * d) * ((t + d) / 2) = 0 := by field_simp; ring
    have q2 : (d + t) / (2 * d) * ((t - d) / 2) ^ 2 + (d - t) / (2 * d) * ((t + d) / 2) ^ 2 = v := by
      have : (d + t) / (2 * d) * ((t - d) / 2) ^ 2 + (d - t) / (2 * d) * ((t + d) / 2) ^ 2 = (d ^ 2 - t ^ 2) / 4 := by field_simp; ring
      rw [this, d2]; ring
    have q3 : (d + t) / (2 * d) * ((t - d) / 2) ^ 3 + (d - t) / (2 * d) * ((t + d) / 2) ^ 3 = t * v := by
      have : (d + t) / (2 * d) * ((t - d) / 2) ^ 3 + (d - t) / (2 * d) * ((t + d) / 2) ^ 3 = t * ((d ^ 2 - t ^ 2) / 4) := by field_simp; ring
      rw [this, d2]; ring
    generalize (d + t) / (2 * d) = a at sum q1 q2 q3 ⊢
    generalize (d - t) / (2 * d) = b at sum q1 q2 q3 ⊢
    generalize (t - d) / 2 = y at q1 q2 q3 ⊢
    generalize (t + d) / 2 = z at q1 q2 q3 ⊢
    interval_cases k
    · rw [← hM1]; linear_combination M₁ * sum + q1
    · rw [← hM2]; linear_combination M₁ ^ 2 * sum + 2 * M₁ * q1 + q2 + hv
    · rw [← hM3]; linear_combination M₁ ^ 3 * sum + 3 * M₁ ^ 2 * q1 + 3 * M₁ * q2 + q3 + tv + 3 * M₁ * hv
  -- the mean of a cubic by the two ages
  have cubic : ∀ c₀ c₁ c₂ c₃ : ℝ, ∫ s, (c₀ + c₁ * R s ^ 1 + c₂ * R s ^ 2 + c₃ * R s ^ 3) ∂expo =
      (d + t) / (2 * d) * (c₀ + c₁ * (M₁ + (t - d) / 2) + c₂ * (M₁ + (t - d) / 2) ^ 2 + c₃ * (M₁ + (t - d) / 2) ^ 3) +
        (d - t) / (2 * d) * (c₀ + c₁ * (M₁ + (t + d) / 2) + c₂ * (M₁ + (t + d) / 2) ^ 2 + c₃ * (M₁ + (t + d) / 2) ^ 3) := fun c₀ c₁ c₂ c₃ => by
    rw [four_terms i1 i2 i]
    have a1 := mk 1 (by norm_num) (by norm_num)
    have a2 := mk 2 (by norm_num) (by norm_num)
    have a3 := mk 3 (by norm_num) (by norm_num)
    unfold mom at a1 a2 a3
    rw [← a1, ← a2, ← a3]
    linear_combination (-c₀) * sum
  have int : ∀ c₀ c₁ c₂ c₃ : ℝ, Integrable (fun s => c₀ + c₁ * R s ^ 1 + c₂ * R s ^ 2 + c₃ * R s ^ 3) expo := fun c₀ c₁ c₂ c₃ =>
    (((integrable_const _).add (i1.const_mul _)).add (i2.const_mul _)).add (i.const_mul _)
  have gap0 : M₁ + (t + d) / 2 - (M₁ + (t - d) / 2) = d := by ring
  generalize M₁ + (t - d) / 2 = x₁ at mk cubic gap0
  generalize M₁ + (t + d) / 2 = x₂ at mk cubic gap0
  generalize (d + t) / (2 * d) = w₁ at n1 sum mk cubic
  generalize (d - t) / (2 * d) = w₂ at n2 sum mk cubic
  refine ⟨x₁, x₂, w₁, w₂, n1, n2, sum, mk, fun c hc => ?_, fun c hc => ?_⟩
  · have e : ∀ s, -c * x₂ ^ 2 + (x₂ ^ 2 + 2 * c * x₂) * R s ^ 1 + (-c - 2 * x₂) * R s ^ 2 + 1 * R s ^ 3 = (R s - c) * (R s - x₂) ^ 2 := fun s => by ring
    have n : 0 ≤ᵐ[expo] fun s => -c * x₂ ^ 2 + (x₂ ^ 2 + 2 * c * x₂) * R s ^ 1 + (-c - 2 * x₂) * R s ^ 2 + 1 * R s ^ 3 := by
      filter_upwards [expo_after] with s hs
      rw [e, Pi.zero_apply]; exact mul_nonneg (by linarith [hc s hs]) (sq_nonneg _)
    have p : 0 < ∫ s, (-c * x₂ ^ 2 + (x₂ ^ 2 + 2 * c * x₂) * R s ^ 1 + (-c - 2 * x₂) * R s ^ 2 + 1 * R s ^ 3) ∂expo := by
      refine lt_of_le_of_ne (integral_nonneg_of_ae n) fun q => ?_
      have z := (integral_eq_zero_iff_of_nonneg_ae n (int _ _ _ _)).mp q.symm
      have at2 : expo (R ⁻¹' {x₂}) = 0 := by rw [← Measure.map_apply h.meas (measurableSet_singleton x₂)]; exact square_below.atom h x₂
      have f : ∀ᵐ s ∂expo, False := by
        filter_upwards [z, expo_after, compl_mem_ae_iff.mpr at2] with s h1 h2 h3
        rw [e, Pi.zero_apply] at h1
        rcases mul_eq_zero.mp h1 with k | k
        · linarith [hc s h2]
        · exact h3 (sub_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp k))
      obtain ⟨-, h⟩ := f.exists
      exact h
    rw [cubic] at p
    have p' : 0 < w₁ * ((x₁ - c) * d ^ 2) := by rw [← gap0]; linarith
    have := pos_of_mul_pos_left (pos_of_mul_pos_right p' n1.le) (sq_nonneg d)
    constructor <;> linarith
  · have e : ∀ s, c * x₁ ^ 2 + (-x₁ ^ 2 - 2 * c * x₁) * R s ^ 1 + (c + 2 * x₁) * R s ^ 2 + -1 * R s ^ 3 = (c - R s) * (R s - x₁) ^ 2 := fun s => by ring
    have n : 0 ≤ ∫ s, (c * x₁ ^ 2 + (-x₁ ^ 2 - 2 * c * x₁) * R s ^ 1 + (c + 2 * x₁) * R s ^ 2 + -1 * R s ^ 3) ∂expo := by
      refine integral_nonneg_of_ae ?_
      filter_upwards [expo_after] with s hs
      rw [e, Pi.zero_apply]; exact mul_nonneg (by linarith [hc s hs]) (sq_nonneg _)
    rw [cubic] at n
    have n' : 0 ≤ w₂ * ((c - x₂) * d ^ 2) := by rw [← gap0]; linarith
    have := nonneg_of_mul_nonneg_left (nonneg_of_mul_nonneg_right n' n2) (by positivity : 0 < d ^ 2)
    constructor <;> linarith

lemma place_rising {γ α β : ℝ} {a : WithBot ℝ} {b : WithTop ℝ} (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) : Rising (place γ α β a b) := by
  refine ⟨place_meas _ _ _ _ _, fun s hs => ?_, fun s hs s' _ l => place_strict hα hβ h (le_of_lt hs) l⟩
  obtain ⟨p0, p1⟩ := chance_above hα hβ h
  have a0 := hazardAt_nonneg (γ := γ) (a := a) hα hβ
  have i := (exp_pos _).trans_le (lag_inside p1 (le_of_lt hs))
  have l0 := lag_pos p0 p1 hs
  have c : ContinuousAt (lag (chanceIn γ α β a b)) s := ((by fun_prop : ContinuousAt (fun s => 1 - chanceIn γ α β a b * (1 - exp (-s))) s).log i.ne').neg
  have n : hazardAt γ α β a + lag (chanceIn γ α β a b) s ≠ 0 := by linarith
  exact ((((continuousAt_const.add c).rpow_const (Or.inl n)).const_mul α).const_add γ).continuousWithinAt

/-- **For each Weibull, and all windows that it can be seen through, there are ages for which it is an answer**: two in each window, with weights. So the theorems on answers are not empty, for any shape
and any windows. -/
theorem some_ages {J : Type*} [Fintype J] {γ α β : ℝ} (hα : 0 < α) (hβ : 0 < β) (a : J → WithBot ℝ) (b : J → WithTop ℝ) (h : ∀ j, Sees γ (a j) (b j)) :
    ∃ D : AgesThroughWindows (J × Bool), (∀ i, D.a i = a i.1 ∧ D.b i = b i.1) ∧ (∀ j, D.x (j, true) ≠ D.x (j, false)) ∧ D.Answer γ α β := by
  have T := fun j => two_ages_for (place_rising hα hβ (h j)) (place_pow hα hβ (h j) 3)
  choose x₁ x₂ n₁ n₂ h1 h2 h3 h4 h5 h6 using T
  have above : ∀ j, γ < x₁ j ∧ γ < x₂ j := fun j => h5 j γ fun s hs => (place_after hα hβ (h j) hs).1
  have after : ∀ j, a j < (x₁ j : WithBot ℝ) ∧ a j < (x₂ j : WithBot ℝ) := fun j => by
    have k := h5 j
    have q := fun s hs => (place_after hα hβ (h j) (s := s) hs).2
    generalize a j = a' at k q ⊢
    induction a' using WithBot.recBotCoe with
    | bot => exact ⟨WithBot.bot_lt_coe _, WithBot.bot_lt_coe _⟩
    | coe a' =>
      obtain ⟨k1, k2⟩ := k a' fun s hs => WithBot.coe_lt_coe.mp (q s hs)
      exact ⟨WithBot.coe_lt_coe.mpr k1, WithBot.coe_lt_coe.mpr k2⟩
  have before : ∀ j, (x₁ j : WithTop ℝ) ≤ b j ∧ (x₂ j : WithTop ℝ) ≤ b j := fun j => by
    have k := h6 j
    have hj := h j
    generalize b j = b' at k hj ⊢
    induction b' using WithTop.recTopCoe with
    | top => exact ⟨le_top, le_top⟩
    | coe b' =>
      have e : distGiven γ α β (a j) b' b' = 1 := div_self (chance_above hα hβ hj).1.ne'
      obtain ⟨k1, k2⟩ := k b' fun s hs => (place_le_iff hα hβ hj (WithTop.coe_lt_coe.mp hj.1).le hs).mpr (by rw [e]; linarith [exp_pos (-s)])
      exact ⟨WithTop.coe_le_coe.mpr k1, WithTop.coe_le_coe.mpr k2⟩
  have differ : ∀ j, x₁ j ≠ x₂ j := fun j q => by
    have v := rising_var (place_rising hα hβ (h j)) (place_pow hα hβ (h j) 2)
    have m1 := h4 j 1 (by norm_num) (by norm_num)
    have m2 := h4 j 2 (by norm_num) (by norm_num)
    rw [← m1, ← m2, q, ← add_mul, ← add_mul, h3 j] at v
    simp at v
  refine ⟨⟨fun i => if i.2 then x₁ i.1 else x₂ i.1, fun i => if i.2 then n₁ i.1 else n₂ i.1, fun i => a i.1, fun i => b i.1, ?_, ?_, ?_⟩, fun i => ⟨rfl, rfl⟩, fun j => by simpa using differ j,
    ⟨?_, hα, hβ⟩, fun k k1 k3 => ?_⟩
  · rintro ⟨j, _ | _⟩ <;> simp [after j]
  · rintro ⟨j, _ | _⟩ <;> simp [before j]
  · rintro ⟨j, _ | _⟩ <;> simp [h1 j, h2 j]
  · rintro ⟨j, _ | _⟩ <;> simp [above j]
  · simp only [AgesThroughWindows.total, AgesThroughWindows.expected]
    rw [Fintype.sum_prod_type, Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun j _ => ?_
    have := h4 j k k1 k3
    rw [mom, ← moment_by_exponential hα hβ (h j)] at this
    simp only [Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false]
    rw [this, ← add_mul, h3 j, one_mul]

/-- **Theorem 3 on the answers can be met**: for each Weibull with a shape above 1 and each window that it can be seen through there are ages for which it is the only answer. -/
theorem only_answer_met {γ α β : ℝ} (hα : 0 < α) (hβ : 1 < β) {a : WithBot ℝ} {b : WithTop ℝ} (h : Sees γ a b) :
    ∃ D : AgesThroughWindows (Unit × Bool), D.OneWindow a b ∧ ∀ γ' α' β', D.Answer γ' α' β' ↔ (γ', α', β') = (γ, α, β) := by
  obtain ⟨D, h1, -, h2⟩ := some_ages (J := Unit) hα (by linarith) (fun _ => a) (fun _ => b) fun _ => h
  refine ⟨D, h1, fun γ' α' β' => ⟨high_shape_only D h1 h2 (Or.inl hβ) γ' α' β', fun q => ?_⟩⟩
  simp only [Prod.mk.injEq] at q
  obtain ⟨rfl, rfl, rfl⟩ := q
  exact h2

/-- **Two answers can be met**: for each Weibull with a shape below 1 and an offset before the entry there are ages with just two answers, this one and one that starts after the entry. -/
theorem two_answers_met {γ α β a : ℝ} (hα : 0 < α) (hβ : 0 < β) (hγ : γ < a) (hb : β < 1) :
    ∃ (D : AgesThroughWindows (Unit × Bool)) (q : ℝ × ℝ × ℝ), D.OneWindow a ⊤ ∧ a < q.1 ∧ ∀ γ' α' β', D.Answer γ' α' β' ↔ (γ', α', β') = (γ, α, β) ∨ (γ', α', β') = q := by
  obtain ⟨γ', α', β', j1, j2, j3, j4, s, -⟩ := low_partner hα hβ hγ hb
  have j3 := hβ.trans j3
  obtain ⟨D, h1, h2, h3⟩ := some_ages (J := Unit) j2 j3 (fun _ => (a : WithBot ℝ)) (fun _ => ⊤) fun _ => sees_entry γ' a
  have hw : D.OneWindow a ⊤ := h1
  have hv := sample_spread D ⟨_, _, h2 ()⟩
  have hm := sample_after D hw
  have ans : D.Answer γ α β := ⟨⟨before_member D hw hγ.le, hα, hβ⟩, fun k k1 k3 => by
    rw [h3.2 k k1 k3, expected_one D hw, expected_one D hw, s k k1 k3]⟩
  have H := ((answer_iff D hw hv γ α β).mp ans).2
  have H' := ((answer_iff D hw hv γ' α' β').mp h3).2
  have hr := (side_of_shape hm hv hα hβ hγ H).1 hb
  obtain ⟨tr, ⟨t0, hW⟩, -⟩ := one_ratio (ratio_pos hm hv)
  have ht := one_div_pos.mpr j3
  obtain ⟨k1, k2, -⟩ := (entry_after (g := sampleG D) hm hv t0 hW).2.2 γ' α' β' j1.le j2 j3 H'
  obtain ⟨B, -, -, two⟩ := high_answers D hw hv hr t0 hW
  obtain ⟨b1, b2⟩ := B.mp ⟨γ, α, β, hγ, ans⟩
  obtain ⟨p, q, p1, q1, all⟩ := two _ ht k1 b1 b2 fun i => k2 ▸ h3.1.1 i
  have e : (γ, α, β) = p := by
    rcases (all γ α β).mp ans with r | r
    · exact r
    · rw [← r] at q1; exact absurd q1 (not_lt.mpr hγ.le)
  exact ⟨D, q, hw, q1, fun x y z => by rw [all, e]⟩

/-! ## Theorem 4 -/

/-- **Theorem 4, part 1, can be met**: for each Weibull with a shape above 1 and an offset before the entry. -/
theorem entry_low_met {γ α β a : ℝ} (hα : 0 < α) (hβ : 1 < β) (hγ : γ < a) : ∃ m v g tr wG, a < m ∧ 0 < v ∧ √v / (m - a) < 1 ∧ 0 < tr ∧ W tr = √v / (m - a) ∧ 0 < wG ∧
    spread (logRun wG) = √v / (m - a) ∧ skewP (logRun wG) < g ∧ g < K tr ∧ HasThree γ α β a m v g := by
  have hβ' : 0 < β := by linarith
  obtain ⟨hm, hv⟩ := three_numbers (γ := γ) a hα hβ'
  have h : HasThree γ α β a (meanOf (lawGiven γ α β a ⊤)) (varOf (lawGiven γ α β a ⊤)) (skewOf (lawGiven γ α β a ⊤)) := ⟨rfl, rfl, rfl⟩
  have hr := (side_of_shape hm hv hα hβ' hγ h).2 hβ
  obtain ⟨tr, ⟨t0, hW⟩, -⟩ := one_ratio (ratio_pos hm hv)
  obtain ⟨wG, ⟨w0, hG⟩, -⟩ := one_gompertz (ratio_pos hm hv) hr
  obtain ⟨k1, k2⟩ := (entry_low hm hv hr t0 hW w0 hG).2.1.mp ⟨γ, α, β, hγ, hα, hβ', h⟩
  exact ⟨_, _, _, tr, wG, hm, hv, hr, t0, hW, w0, hG, k1, k2, h⟩

/-- **Theorem 4, parts 2 and 4, can be met**: for each Weibull with a shape below 1 and an offset before the entry. -/
theorem entry_high_met {γ α β a : ℝ} (hα : 0 < α) (hβ : 0 < β) (h1 : β < 1) (hγ : γ < a) : ∃ m v g tr, a < m ∧ 0 < v ∧ 1 < √v / (m - a) ∧ 0 < tr ∧ W tr = √v / (m - a) ∧ K tr < g ∧
    HasThree γ α β a m v g := by
  obtain ⟨hm, hv⟩ := three_numbers (γ := γ) a hα hβ
  have h : HasThree γ α β a (meanOf (lawGiven γ α β a ⊤)) (varOf (lawGiven γ α β a ⊤)) (skewOf (lawGiven γ α β a ⊤)) := ⟨rfl, rfl, rfl⟩
  have hr := (side_of_shape hm hv hα hβ hγ h).1 h1
  obtain ⟨tr, ⟨t0, hW⟩, -⟩ := one_ratio (ratio_pos hm hv)
  exact ⟨_, _, _, tr, hm, hv, hr, t0, hW, ((entry_high hm hv hr t0 hW).2.1.mp ⟨γ, α, β, hγ, hα, hβ, h⟩).1, h⟩

/-! ## Theorem 5 -/

/-- **Theorem 5 can be met**: for each Weibull with a shape other than 1 and an offset before the window `(a, b]` there are ages for which it is an answer, and a stretch of offsets around its own at each of
which there is a Weibull with the mean and the mean square, and `T` is above the sum of the cubes at one of its ends and below it at the other. -/
theorem between_met {γ α β a : ℝ} {b : WithTop ℝ} (hα : 0 < α) (hβ : 0 < β) (h1 : β ≠ 1) (hγ : γ < a) (hab : (a : WithTop ℝ) < b) :
    ∃ (D : AgesThroughWindows (Unit × Bool)) (u v : ℝ), D.InOrder ∧ D.Answer γ α β ∧ u < γ ∧ γ < v ∧ (∀ γ' ∈ Icc u v, ∃ α' β', Two D γ' α' β') ∧
      (third D u < D.total 3 ∧ D.total 3 < third D v ∨ third D v < D.total 3 ∧ D.total 3 < third D u) := by
  have hs : Sees γ a b := by
    obtain ⟨d, d1, d2⟩ := exists_between hab
    lift d to ℝ using (d2.trans_le le_top).ne
    exact ⟨(WithTop.coe_lt_coe.mpr hγ).trans hab, d, WithBot.coe_lt_coe.mpr (WithTop.coe_lt_coe.mp d1), d2.le⟩
  obtain ⟨D, h2, -, h3⟩ := some_ages (J := Unit) hα hβ (fun _ => (a : WithBot ℝ)) (fun _ => b) fun _ => hs
  have hw : D.OneWindow a b := h2
  have ho := one_window_order D hw
  have t : Two D γ α β := ⟨h3.1, h3.2 1 le_rfl (by norm_num), h3.2 2 (by norm_num) (by norm_num)⟩
  obtain ⟨δ, δ0, hδ⟩ := Metric.eventually_nhds_iff.mp ((two_near D ho t (abs_pos.mpr (sub_ne_zero.mpr h1))).and (gt_mem_nhds hγ))
  obtain ⟨u, hu'⟩ : ∃ u, u = γ - δ / 2 := ⟨_, rfl⟩
  obtain ⟨v, hv'⟩ : ∃ v, v = γ + δ / 2 := ⟨_, rfl⟩
  have near : ∀ γ' ∈ Icc u v, dist γ' γ < δ := fun γ' hγ' => by rw [Real.dist_eq, abs_lt]; constructor <;> linarith [hγ'.1, hγ'.2]
  have ex : ∀ γ' ∈ Icc u v, ∃ α' β', Two D γ' α' β' := fun γ' hγ' => by
    obtain ⟨⟨α', β', k, -⟩, -⟩ := hδ (near γ' hγ'); exact ⟨α', β', k⟩
  have hu : u < γ := by linarith
  have hv : γ < v := by linarith
  have iu : u ∈ Icc u v := ⟨le_rfl, by linarith⟩
  have iv : v ∈ Icc u v := ⟨by linarith, le_rfl⟩
  have ig : γ ∈ Icc u v := ⟨hu.le, hv.le⟩
  have e : third D γ = D.total 3 := (third_is D ho t).trans (h3.2 3 (by norm_num) le_rfl).symm
  have way := one_way_before D hw (S := Icc u v) ordConnected_Icc (fun γ' hγ' => (hδ (near γ' hγ')).2.le) ex fun γ' hγ' α' β' k => by
    obtain ⟨⟨α'', β'', k', l1, l2⟩, -⟩ := hδ (near γ' hγ')
    rw [(one_at_offset D ho k k').2]
    intro q
    rw [q] at l1 l2
    have : |β - 1| < |β - 1| := abs_lt.mpr ⟨by linarith, by linarith⟩
    exact lt_irrefl _ this
  refine ⟨D, u, v, ho, h3, hu, hv, ex, ?_⟩
  rw [← e]
  rcases way with w | w
  · exact Or.inl ⟨w iu ig hu, w ig iv hv⟩
  · exact Or.inr ⟨w ig iv hv, w iu ig hu⟩

end Surpyval.MeasureOffsetMomentsExamples

#print axioms Surpyval.MeasureOffsetMomentsExamples.two_turns_met
#print axioms Surpyval.MeasureOffsetMomentsExamples.three_turns_met
#print axioms Surpyval.MeasureOffsetMomentsExamples.four_turns_met
#print axioms Surpyval.MeasureOffsetMomentsExamples.low_first_met
#print axioms Surpyval.MeasureOffsetMomentsExamples.high_first_met
#print axioms Surpyval.MeasureOffsetMomentsExamples.low_partner
#print axioms Surpyval.MeasureOffsetMomentsExamples.exponentials_same
#print axioms Surpyval.MeasureOffsetMomentsExamples.some_ages
#print axioms Surpyval.MeasureOffsetMomentsExamples.only_answer_met
#print axioms Surpyval.MeasureOffsetMomentsExamples.two_answers_met
#print axioms Surpyval.MeasureOffsetMomentsExamples.entry_low_met
#print axioms Surpyval.MeasureOffsetMomentsExamples.entry_high_met
#print axioms Surpyval.MeasureOffsetMomentsExamples.between_met
