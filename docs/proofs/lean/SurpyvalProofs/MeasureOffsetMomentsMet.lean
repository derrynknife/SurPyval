import SurpyvalProofs.MeasureOffsetMomentsNone
import SurpyvalProofs.MeasureOffsetMomentsExamples
import SurpyvalProofs.MeasureWindowMomentsAnswer

/-!
# What Theorems 6 to 9 ask for can be met

For `docs/proofs/moments_offset_windows.rst`: for each theorem about one window, laws or ages for which all of its conditions hold, so that none is about nothing.

* `two_ages_of_law`: for each law by its density in a window there are two ages with weights in it that have its mean, variance and skewness.
* `tilt_met` (Theorem 6), `before_met`, `after_met`, `gumbel_met` (Theorem 7), `same_mean_met`, `unlike_one_met` (Theorem 8), `rising_met`, `power_met` (Theorem 9), and `wide_met`,
  `gumbel_ages_met`, `low_ages_met`, `high_ages_met`, `narrow_met` (its list).
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.MeasureOffsetMomentsMet

open MeasureOffsetMomentsTurns MeasureOffsetMomentsSlopes MeasureOffsetMomentsLaw MeasureOffsetMomentsPlace MeasureOffsetMomentsSkew MeasureOffsetMomentsCurves MeasureOffsetMomentsWindow
  MeasureOffsetMomentsDensity MeasureOffsetMomentsOthers MeasureOffsetMomentsSpreads MeasureOffsetMomentsCubes MeasureOffsetMomentsFromStart MeasureOffsetMomentsBounds MeasureOffsetMomentsNone
  MeasureOffsetMomentsEntry MeasureOffsetMomentsAlong MeasureOffsetMomentsExamples

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## Two ages -/

/-- The ages `m - s r` and `m + s / r` with the weights `1 / (1 + r ^ 2)` and `r ^ 2 / (1 + r ^ 2)`: the mean is `m`, the variance `s ^ 2` and the skewness `1 / r - r`. -/
theorem ages_about_mean {m s r b : ℝ} {a : WithBot ℝ} (hs : 0 < s) (hr : 0 < r) (ha : a < ((m - s * r : ℝ) : WithBot ℝ)) (hb : m + s / r ≤ b) :
    ∃ D : AgesThroughWindows Bool, D.OneWindow a b ∧ D.x true ≠ D.x false ∧ (sampleM D = m ∧ sampleV D = s ^ 2) ∧ sampleG D = 1 / r - r := by
  have p := mul_pos hs hr
  have q := div_pos hs hr
  let D : AgesThroughWindows Bool :=
    { x := fun i => if i then m - s * r else m + s / r
      n := fun i => if i then 1 / (1 + r ^ 2) else r ^ 2 / (1 + r ^ 2)
      a := fun _ => a
      b := fun _ => b
      after := fun i => by
        cases i
        · exact ha.trans (WithBot.coe_lt_coe.mpr (show m - s * r < m + s / r by linarith))
        · exact ha
      before := fun i => by
        cases i
        · exact WithTop.coe_le_coe.mpr hb
        · exact WithTop.coe_le_coe.mpr (show m - s * r ≤ b by linarith)
      weight := fun i => by cases i <;> simp <;> positivity }
  have e1 : sampleM D = m := by
    simp only [sampleM, D, Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false]; field_simp; ring
  have n : ∑ i, D.n i = 1 := by simp only [D, Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false]; field_simp
  have e2 : sampleV D = s ^ 2 := by
    rw [sampleV, e1, n]; simp only [D, Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false]; field_simp; ring
  refine ⟨D, fun _ => ⟨rfl, rfl⟩, ?_, ⟨e1, e2⟩, ?_⟩
  · simp only [D, ite_true, Bool.false_eq_true, ite_false]; linarith
  · rw [sampleG, e1, e2, n, sqrt_sq hs.le]; simp only [D, Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false]; field_simp; ring

/-- For each law by its density the two ages with its three numbers are inside its window. -/
lemma two_inside_law {w r : ℝ → ℝ} {u a : WithBot ℝ} {b : ℝ} (F : Begins w r u a b) :
    ∃ t, 0 < t ∧ 1 / t - t = skewOf (lawBy w a b) ∧ u < ((meanOf (lawBy w a b) - √(varOf (lawBy w a b)) * t : ℝ) : WithBot ℝ) ∧ meanOf (lawBy w a b) + √(varOf (lawBy w a b)) / t < b := by
  have P := F.probability
  have v := F.var_pos
  have i3 := F.moment_finite (le_refl 3)
  have i2 := F.moment_finite (show 2 ≤ 3 by norm_num)
  have i1 : Integrable (fun x : ℝ => x) (lawBy w a b) := by simpa using F.moment_finite (show 1 ≤ 3 by norm_num)
  obtain ⟨s, hs⟩ : ∃ s, s = √(varOf (lawBy w a b)) := ⟨_, rfl⟩
  have s0 : 0 < s := hs ▸ sqrt_pos.mpr v
  have s2 : varOf (lawBy w a b) = s ^ 2 := by rw [hs, sq_sqrt v.le]
  have e2 := var_by_moments i2
  have e3 := third_by_moments i3
  have g : ∫ x, (x - meanOf (lawBy w a b)) ^ 3 ∂lawBy w a b = skewOf (lawBy w a b) * s ^ 3 := by rw [skewOf, ← hs, div_mul_cancel₀ _ (by positivity)]
  rw [s2] at e2
  rw [g] at e3
  have m1 : ∫ x, x ∂lawBy w a b = meanOf (lawBy w a b) := rfl
  obtain ⟨t, ht, t0⟩ : ∃ t, t = (-skewOf (lawBy w a b) + √(skewOf (lawBy w a b) ^ 2 + 4)) / 2 ∧ 0 < t := by
    refine ⟨_, rfl, ?_⟩
    have : |skewOf (lawBy w a b)| < √(skewOf (lawBy w a b) ^ 2 + 4) := by rw [← sqrt_sq_eq_abs]; exact sqrt_lt_sqrt (sq_nonneg _) (by linarith)
    have := le_abs_self (skewOf (lawBy w a b)); linarith
  have tg : 1 - t ^ 2 = skewOf (lawBy w a b) * t := by
    have := sq_sqrt (show 0 ≤ skewOf (lawBy w a b) ^ 2 + 4 by positivity)
    rw [ht]; nlinarith
  rw [← hs]
  generalize hM : meanOf (lawBy w a b) = m at *
  generalize skewOf (lawBy w a b) = G at *
  obtain ⟨M2, hM2⟩ : ∃ M2, ∫ x, x ^ 2 ∂lawBy w a b = M2 := ⟨_, rfl⟩
  obtain ⟨M3, hM3⟩ : ∃ M3, ∫ x, x ^ 3 ∂lawBy w a b = M3 := ⟨_, rfl⟩
  rw [hM2] at e2
  rw [hM2, hM3] at e3
  have cube : ∀ c d : ℝ, Integrable (fun x => (x - c) * (x - d) ^ 2) (lawBy w a b) ∧ ∫ x, (x - c) * (x - d) ^ 2 ∂lawBy w a b = M3 - (c + 2 * d) * M2 + (d ^ 2 + 2 * c * d) * m - c * d ^ 2 := fun c
      d => by
    have e : ∀ x : ℝ, (x - c) * (x - d) ^ 2 = -(c * d ^ 2) + (d ^ 2 + 2 * c * d) * x + -(c + 2 * d) * x ^ 2 + 1 * x ^ 3 := fun x => by ring
    constructor
    · simp only [e]; exact (((integrable_const _).add (i1.const_mul _)).add (i2.const_mul _)).add (i3.const_mul _)
    · rw [integral_congr_ae (Eventually.of_forall e), four_terms i1 i2 i3, m1, hM2, hM3]; ring
  have hG : G = (1 - t ^ 2) / t := by rw [tg]; field_simp
  have f2 : M2 = s ^ 2 + m ^ 2 := by linarith
  have f3 : M3 = (1 - t ^ 2) / t * s ^ 3 + 3 * m * (s ^ 2 + m ^ 2) - 2 * m ^ 3 := by rw [← hG, ← f2]; linarith
  refine ⟨t, t0, by field_simp; linarith, ?_, ?_⟩
  · induction u using WithBot.recBotCoe with
    | bot => exact WithBot.bot_lt_coe _
    | coe u =>
      have k := F.mean_pos_but (f := fun x => (x - u) * (x - (m + s / t)) ^ 2) (d := m + s / t) (fun x hx => by
        have h1 := sub_pos.mpr (WithBot.coe_lt_coe.mp hx.1)
        exact ⟨mul_nonneg h1.le (sq_nonneg _), fun n => mul_pos h1 (sq_pos_of_ne_zero (sub_ne_zero.mpr n))⟩) (cube _ _).1
      rw [(cube _ _).2, f2, f3, show (1 - t ^ 2) / t * s ^ 3 + 3 * m * (s ^ 2 + m ^ 2) - 2 * m ^ 3 - (u + 2 * (m + s / t)) * (s ^ 2 + m ^ 2) + ((m + s / t) ^ 2 + 2 * u * (m + s / t)) * m -
        u * (m + s / t) ^ 2 = (m - s * t - u) * (s ^ 2 * (1 + t ^ 2) / t ^ 2) by field_simp; ring] at k
      exact WithBot.coe_lt_coe.mpr (by linarith [pos_of_mul_pos_left k (by positivity)])
  · have k := F.mean_pos_but (f := fun x => -((x - b) * (x - (m - s * t)) ^ 2)) (d := m - s * t) (fun x hx => by
      have h1 := sub_pos.mpr (WithTop.coe_lt_coe.mp hx.2)
      rw [show -((x - b) * (x - (m - s * t)) ^ 2) = (b - x) * (x - (m - s * t)) ^ 2 by ring]
      exact ⟨mul_nonneg h1.le (sq_nonneg _), fun n => mul_pos h1 (sq_pos_of_ne_zero (sub_ne_zero.mpr n))⟩) (cube _ _).1.neg
    rw [integral_neg, (cube _ _).2, f2, f3, show -((1 - t ^ 2) / t * s ^ 3 + 3 * m * (s ^ 2 + m ^ 2) - 2 * m ^ 3 - (b + 2 * (m - s * t)) * (s ^ 2 + m ^ 2) +
      ((m - s * t) ^ 2 + 2 * b * (m - s * t)) * m - b * (m - s * t) ^ 2) = (b - (m + s / t)) * (s ^ 2 * (1 + t ^ 2)) by field_simp; ring] at k
    linarith [pos_of_mul_pos_left k (by positivity)]

/-- **For each law by its density in a window two ages with weights have its mean, its variance and its skewness**, also in a window that starts earlier. -/
theorem two_ages_of_law {w r : ℝ → ℝ} {u a a' : WithBot ℝ} {b : ℝ} (F : Begins w r u a b) (ha : a' ≤ u) :
    ∃ D : AgesThroughWindows Bool, D.OneWindow a' b ∧ D.x true ≠ D.x false ∧ (sampleM D = meanOf (lawBy w a b) ∧ sampleV D = varOf (lawBy w a b)) ∧ sampleG D = skewOf (lawBy w a b) := by
  obtain ⟨t, h1, h2, h3, h4⟩ := two_inside_law F
  obtain ⟨D, k1, k2, ⟨k3, k4⟩, k5⟩ := ages_about_mean (sqrt_pos.mpr F.var_pos) h1 (ha.trans_lt h3) h4.le
  exact ⟨D, k1, k2, ⟨k3, k4.trans (sq_sqrt F.var_pos.le)⟩, k5.trans h2⟩

/-! ## Theorems 6 to 8 -/

section Weib

variable {γ α β : ℝ}

/-- **Theorem 6 can be met**: for each Weibull seen through a window with an end there is a `T` with its mean. -/
theorem tilt_met {a : WithBot ℝ} {b : ℝ} (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) : ∃! c, (a = ⊥ → 0 < c) ∧ meanOf (tiltLaw c a b) = meanOf (lawGiven γ α β a b) := by
  have F := weibull_begins hα hβ h
  exact one_tilt ((le_max_left _ _).trans_lt F.mean_inside.1) (WithTop.coe_lt_coe.mp F.mean_inside.2)

variable {a : WithBot ℝ} {b : WithTop ℝ}

/-- At the offsets near that of a Weibull there is one with its mean and mean square. -/
lemma near_offset (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) : ∀ᶠ γ' in 𝓝 γ, ∃ α' β', (0 < α' ∧ 0 < β') ∧ momentGiven γ α β 1 a b = momentGiven γ' α' β' 1 a b ∧
    momentGiven γ α β 2 a b = momentGiven γ' α' β' 2 a b := by
  obtain ⟨D, h1, -, h2⟩ := some_ages (J := Unit) hα hβ (fun _ => a) (fun _ => b) fun _ => h
  have hw : D.OneWindow a b := h1
  filter_upwards [two_near D (one_window_order D hw) ⟨h2.1, h2.2 1 le_rfl (by norm_num), h2.2 2 (by norm_num) (by norm_num)⟩ one_pos] with γ' hγ'
  obtain ⟨α', β', ⟨m, e1, e2⟩, -⟩ := hγ'
  refine ⟨α', β', m.2, ?_, ?_⟩
  · have := (h2.2 1 le_rfl (by norm_num)).symm.trans e1
    rw [expected_one D hw, expected_one D hw] at this; exact mul_left_cancel₀ (number_pos D).ne' this
  · have := (h2.2 2 (by norm_num) (by norm_num)).symm.trans e2
    rw [expected_one D hw, expected_one D hw] at this; exact mul_left_cancel₀ (number_pos D).ne' this

/-- **Theorem 7, part 1, can be met**, for each shape but 1. -/
theorem before_met {a : ℝ} (hα : 0 < α) (hβ : 0 < β) (h1 : β ≠ 1) (hγ : γ < a) (hb : (a : WithTop ℝ) < b) : ∃ γ' α' β', (γ < γ' ∧ γ' ≤ a) ∧ (0 < α' ∧ 0 < β') ∧
    (momentGiven γ α β 1 a b = momentGiven γ' α' β' 1 a b ∧ momentGiven γ α β 2 a b = momentGiven γ' α' β' 2 a b) ∧ lawGiven γ α β a b ≠ lawGiven γ' α' β' a b := by
  have see : ∀ {g}, g ≤ a → Sees g a b := fun {g} hg => by
    obtain ⟨d, d1, d2⟩ := exists_between hb
    lift d to ℝ using (d2.trans_le le_top).ne
    exact ⟨(WithTop.coe_le_coe.mpr hg).trans_lt hb, d, WithBot.coe_lt_coe.mpr (WithTop.coe_lt_coe.mp d1), d2.le⟩
  obtain ⟨γ', ⟨α', β', ⟨k1, k2⟩, k3⟩, k4⟩ := (((near_offset hα hβ (see hγ.le)).filter_mono nhdsWithin_le_nhds).and (Ioo_mem_nhdsGT hγ)).exists
  refine ⟨γ', α', β', ⟨k4.1, k4.2.le⟩, ⟨k1, k2⟩, k3, fun e => ?_⟩
  rcases (same_law_same_weibull hα hβ k1 k2 k4.1.le (see k4.2.le) (by rw [e])).2 with q | q
  · exact absurd q k4.1.ne
  · exact h1 q

/-- **Theorem 7, part 2, and Theorem 8, part 2, can be met**: for each Weibull that starts in the window there is a later one with its mean and mean square, and by Theorem 8 a lower shape. -/
theorem after_met (hα : 0 < α) (hβ : 0 < β) (ha : a ≤ (γ : WithBot ℝ)) (hb : (γ : WithTop ℝ) < b) : ∃ γ' α' β', (γ < γ' ∧ (γ' : WithTop ℝ) < b) ∧ (0 < α' ∧ 0 < β') ∧
    (momentGiven γ α β 1 a b = momentGiven γ' α' β' 1 a b ∧ momentGiven γ α β 2 a b = momentGiven γ' α' β' 2 a b) ∧ ¬(β < β' ∧ β' < 1) := by
  have F := weibull_late hα hβ ha hb
  obtain ⟨d, d1, d2⟩ := exists_between hb
  lift d to ℝ using (d2.trans_le le_top).ne
  obtain ⟨γ', ⟨α', β', ⟨k1, k2⟩, k3⟩, k4⟩ :=
    (((near_offset hα hβ ⟨hb, F.some.mono (after_sub F.from_start)⟩).filter_mono nhdsWithin_le_nhds).and (Ioo_mem_nhdsGT (WithTop.coe_lt_coe.mp d1))).exists
  have hb' := (WithTop.coe_lt_coe.mpr k4.2).trans d2
  exact ⟨γ', α', β', ⟨k4.1, hb'⟩, ⟨k1, k2⟩, k3, fun q => absurd q.1 (cube_order_from_start hα hβ k1 k2 ha k4.1 hb' k3.1 k3.2).1.not_gt⟩

/-- **Theorem 8, part 1, can be met**: for each Weibull that starts in the window there is a later one with its mean and its shape. -/
theorem same_mean_met (hα : 0 < α) (hβ : 0 < β) (ha : a ≤ (γ : WithBot ℝ)) (hb : (γ : WithTop ℝ) < b) : ∃ γ' α', (γ < γ' ∧ (γ' : WithTop ℝ) < b) ∧ 0 < α' ∧
    meanOf (lawGiven γ α β a b) = meanOf (lawGiven γ' α' β a b) := by
  have F := weibull_late hα hβ ha hb
  obtain ⟨d, d1, d2⟩ := exists_between hb
  lift d to ℝ using (d2.trans_le le_top).ne
  obtain ⟨D, h1, -, h2⟩ := some_ages (J := Unit) hα hβ (fun _ => a) (fun _ => b) fun _ => ⟨hb, F.some.mono (after_sub F.from_start)⟩
  have hw : D.OneWindow a b := h1
  obtain ⟨γ', ⟨α', k1, k2⟩, k4⟩ := (((scale_near D h2.1 (h2.2 1 le_rfl (by norm_num)) tendsto_id tendsto_const_nhds).filter_mono nhdsWithin_le_nhds).and
    (Ioo_mem_nhdsGT (WithTop.coe_lt_coe.mp d1))).exists
  have hb' := (WithTop.coe_lt_coe.mpr k4.2).trans d2
  refine ⟨γ', α', ⟨k4.1, hb'⟩, k1, ?_⟩
  have := (h2.2 1 le_rfl (by norm_num)).symm.trans k2
  rw [expected_one D hw, expected_one D hw] at this
  exact F.mean.trans ((mul_left_cancel₀ (number_pos D).ne' this).trans (weibull_late k1 hβ (ha.trans (WithBot.coe_le_coe.mpr k4.1.le)) hb').mean.symm)

/-- **Theorem 7, part 3, can be met**: for each Gumbel and each shape there is a Weibull with an offset with its mean and mean square. -/
theorem gumbel_met {κ μ : ℝ} (hκ : 0 < κ) (hμ : 0 < μ) (hβ : 0 < β) : ∃ γ α, 0 < α ∧ momentGiven γ α β 1 ⊥ ⊤ = momentBy (fun x => exp (κ * x - μ * exp (κ * x))) 1 ⊥ ⊤ ∧
    momentGiven γ α β 2 ⊥ ⊤ = momentBy (fun x => exp (κ * x - μ * exp (κ * x))) 2 ⊥ ⊤ := by
  have G := gumbel_begins hκ hμ (a := ⊥) (b := ⊤) ⟨0, WithBot.bot_lt_coe 0, WithTop.coe_lt_top 0⟩
  have t0 := one_div_pos.mpr hβ
  have C := power_curve t0
  have v := rising_var C.rising (power_pow t0 2)
  have hne : (span ⊥ ⊤).Nonempty := ⟨0, WithBot.bot_lt_coe 0, le_top⟩
  have s0 := sqrt_pos.mpr (div_pos G.var_pos v)
  obtain ⟨e1, e2, -⟩ := line_numbers C (power_pow t0 3) (meanOf (lawBy (fun x => exp (κ * x - μ * exp (κ * x))) ⊥ ⊤) -
    √(varOf (lawBy (fun x => exp (κ * x - μ * exp (κ * x))) ⊥ ⊤) / (mom (power (1 / β)) 2 - mom (power (1 / β)) 1 ^ 2)) * mom (power (1 / β)) 1) s0
  rw [← after_law s0 hβ bot_le hne] at e1 e2
  refine ⟨_, _, s0, (squares_same (weibull_late s0 hβ bot_le (WithTop.coe_lt_top _)) G).mp ⟨e1.trans (by ring), e2.trans ?_⟩⟩
  rw [sq_sqrt (div_pos G.var_pos v).le, div_mul_cancel₀ _ v.ne']

/-- **The last part of Theorem 8 can be met**: for each Weibull with a shape below 1 there are ages for which it is an answer, and no answer has the shape 1 and an offset of no more than `a`. -/
theorem unlike_one_met (hα : 0 < α) (hβ : 0 < β) (h1 : β < 1) (h : Sees γ a b) :
    ∃ D : AgesThroughWindows (Unit × Bool), D.OneWindow a b ∧ D.Answer γ α β ∧ ¬∃ γ α : ℝ, (γ : WithBot ℝ) ≤ a ∧ D.Answer γ α 1 := by
  obtain ⟨D, k1, -, k2⟩ := some_ages (J := Unit) hα hβ (fun _ => a) (fun _ => b) fun _ => h
  exact ⟨D, k1, k2, fun ⟨γ', α', q, r⟩ => h1.ne ((exponential_answers D k1 r q γ α β).mp k2).1.1⟩

end Weib

/-! ## Theorem 9 -/

/-- **Theorem 9, part 1, can be met**, for each Weibull that starts in the window or at its start. -/
theorem rising_met {γ α β b : ℝ} {a : WithBot ℝ} (hα : 0 < α) (hβ : 0 < β) (ha : a ≤ (γ : WithBot ℝ)) (hb : γ < b) :
    ∃ h, h < meanOf (lawGiven γ α β a b) ∧ varOf (lawGiven γ α β a b) = widest b (meanOf (lawGiven γ α β a b)) h ∧
      widest b (meanOf (lawGiven γ α β a b)) h < widest b (meanOf (lawGiven γ α β a b)) a := by
  have F := weibull_late hα hβ ha (WithTop.coe_lt_coe.mpr hb)
  obtain ⟨k1, k2⟩ := spread_from_start hα hβ ha hb
  obtain ⟨⟨⟨-, h1⟩, h2⟩, -⟩ := one_widest (ha.trans_lt F.mean_inside.1) (WithTop.coe_lt_coe.mp F.mean_inside.2) F.var_pos (k1.trans_le k2)
  exact ⟨_, h1, h2.symm, h2.trans_lt (k1.trans_le k2)⟩

section Power

variable {h q a b : ℝ}

/-- A law of part 2 with `q > 0` and `h < a` is spread wider than `T` and less wide than `P_a`. -/
lemma power_law_between (hh : h < a) (hq : 0 < q) (hab : a < b) : varOf (distancePower h (-q) a b) < widest b (meanOf (distancePower h (-q) a b)) a ∧
    ∀ c, meanOf (tiltLaw c a b) = meanOf (distancePower h (-q) a b) → varOf (tiltLaw c a b) < varOf (distancePower h (-q) a b) := by
  have G := power_begins (e := -q) hab (Or.inl hh)
  have m1 : a < meanOf (distancePower h (-q) a b) := WithBot.coe_lt_coe.mp G.mean_inside.1
  have m2 : meanOf (distancePower h (-q) a b) < b := WithTop.coe_lt_coe.mp G.mean_inside.2
  have sub : ∀ {x}, x ∈ openWindow (a : WithBot ℝ) (b : WithTop ℝ) → a < x := fun hx => WithBot.coe_lt_coe.mp hx.1
  constructor
  · obtain ⟨e1, ⟨-, e2⟩, -⟩ := rising_numbers m1 m2
    have P := power_begins hab (Or.inr ⟨rfl, rising_exponent m1 m2⟩)
    rw [← e2]
    refine wider (q := fun x => x - a) P G le_rfl e1 (fun x hx => sub_pos.mpr (sub hx)) fun x hx y hy hxy => ?_
    have hx := sub hx
    have hy := sub hy
    have e : ∀ k z : ℝ, a < z → (z - a) * (k / (z - a) - -q / (z - h)) = k + q - q * (a - h) / (z - h) := fun k z hz => by
      have z1 : z - a ≠ 0 := by linarith
      have z2 : z - h ≠ 0 := by linarith
      field_simp; ring
    have := div_lt_div_of_pos_left (mul_pos hq (sub_pos.mpr hh)) (show 0 < x - h by linarith) (show x - h < y - h by linarith)
    simp only
    rw [e _ x hx, e _ y hy]; linarith
  · intro c hc
    refine wider (q := fun _ => 1) G (tilt_real hab) le_rfl hc.symm (fun _ _ => one_pos) fun x hx y hy hxy => ?_
    have := div_lt_div_of_pos_left hq (show 0 < x - h by linarith [sub hx]) (show x - h < y - h by linarith)
    simp only [neg_div]; linarith

/-- **Theorem 9, part 2, can be met**: for each law of it with `q > 0` and `h < a` there is a Weibull with the offset `a` that has its mean and its variance. By the page on other measures. -/
theorem power_met (hh : h < a) (hq : 0 < q) (hab : a < b) : ∃ α β, (0 < α ∧ 0 < β) ∧ meanOf (lawGiven a α β a b) = meanOf (distancePower h (-q) a b) ∧
    varOf (lawGiven a α β a b) = varOf (distancePower h (-q) a b) := by
  have G := power_begins (e := -q) hab (Or.inl hh)
  have m1 : a < meanOf (distancePower h (-q) a b) := WithBot.coe_lt_coe.mp G.mean_inside.1
  have m2 : meanOf (distancePower h (-q) a b) < b := WithTop.coe_lt_coe.mp G.mean_inside.2
  have lt := (power_law_between hh hq hab).1
  obtain ⟨D, hw, hx, ⟨M, V⟩, -⟩ := two_ages_of_law G le_rfl
  have hD : ∀ i, a < D.x i := fun i => WithBot.coe_lt_coe.mp ((hw i).1 ▸ D.after i)
  have n := number_pos D
  obtain ⟨s1, s2, -⟩ := sample_by_totals D
  change sampleM D = meanOf (distancePower h (-q) a b) at M
  change sampleV D = varOf (distancePower h (-q) a b) at V
  rw [← s1] at s2
  have t1 : D.total 1 = sampleM D * ∑ i, D.n i := by rw [s1, div_mul_cancel₀ _ n.ne']
  have t2 : D.total 2 = (sampleV D + sampleM D ^ 2) * ∑ i, D.n i := by rw [s2]; field_simp; ring
  rw [← M, ← V] at lt
  rw [← M] at m1 m2
  obtain ⟨α, β, h1, h2, h3⟩ := (MeasureWindowMomentsAnswer.common_end (moved D hD) (b := b - a) (fun i => by change start a (D.a i) = 0; rw [(hw i).1]; exact start_late le_rfl)
    (fun i => by change stop a (D.b i) = _; rw [(hw i).2]; rfl)).mpr ⟨fun e => hx (by have := e true false; simp only [moved] at this; linarith), by
      have e1 : (moved D hD).mean 1 = sampleM D - a := by
        change (moved D hD).total 1 / ∑ i, D.n i = _
        rw [(moved_sums D hD one_pos one_pos).1.1, t1]; field_simp
      have e2 : (moved D hD).mean 2 = sampleV D + (sampleM D - a) ^ 2 := by
        change (moved D hD).total 2 / ∑ i, D.n i = _
        rw [(moved_sums D hD one_pos one_pos).2.1, t1, t2]; field_simp; ring
      rw [e1, e2]
      have lt : sampleV D < (b - sampleM D) ^ 2 * ((sampleM D - a) / (sampleM D - a + 2 * (b - sampleM D))) := lt
      have p : 0 < sampleM D - a + 2 * (b - sampleM D) := by linarith
      rw [← mul_div_assoc, lt_div_iff₀ p] at lt
      rw [show 2 * (b - a) - (sampleM D - a) = sampleM D - a + 2 * (b - sampleM D) by ring, lt_div_iff₀ p]; nlinarith⟩
  obtain ⟨-, k1, k2⟩ := (two_iff_solves D hD h1 h2).mpr h3
  rw [expected_one D hw, t1, mul_comm] at k1
  rw [expected_one D hw, t2, mul_comm] at k2
  have k1 := mul_left_cancel₀ n.ne' k1
  have k2 := mul_left_cancel₀ n.ne' k2
  have F := weibull_early h1 h2 (le_refl a) (WithTop.coe_lt_coe.mpr hab)
  have f1 : meanOf (lawGiven a α β a b) = momentGiven a α β 1 a b := F.mean
  have f2 : varOf (lawGiven a α β a b) = momentGiven a α β 2 a b - momentGiven a α β 1 a b ^ 2 := F.var
  rw [← k1] at f1
  rw [← k1, ← k2] at f2
  exact ⟨α, β, ⟨h1, h2⟩, f1.trans M, by rw [f2, ← V]; ring⟩

/-- **The last bound of the list can be met**, and with it those of `none_from_start` and `none_before_start`: for each law of part 2 with `q > 0` and `h < a` there are ages with its mean and
variance, so that `V` is between `V_T` and `V_a`, and with a skewness that is no less than both bounds. -/
theorem high_ages_met (hh : h < a) (hq : 0 < q) (hab : a < b) : ∃ (D : AgesThroughWindows Bool) (c : ℝ), D.OneWindow a b ∧ meanOf (tiltLaw c a b) = sampleM D ∧
    (varOf (tiltLaw c a b) < sampleV D ∧ sampleV D < widest b (sampleM D) a) ∧ AboveRising D a b ∧ AbovePower D a b := by
  have G := power_begins (e := -q) hab (Or.inl hh)
  have m1 := G.mean_inside.1
  have m2 := WithTop.coe_lt_coe.mp G.mean_inside.2
  obtain ⟨lt, gt⟩ := power_law_between hh hq hab
  obtain ⟨c, ⟨-, hc⟩, -⟩ := one_tilt m1 m2
  obtain ⟨⟨⟨h1, h2⟩, h3⟩, -⟩ := one_widest m1 m2 G.var_pos lt
  obtain ⟨g1, ⟨-, g2⟩, -⟩ := rising_numbers h2 m2
  have P := power_begins (h2.trans m2) (Or.inr ⟨rfl, rising_exponent h2 m2⟩)
  have fin : ∀ D : AgesThroughWindows Bool, D.OneWindow a b → sampleM D = meanOf (distancePower h (-q) a b) → sampleV D = varOf (distancePower h (-q) a b) →
      skewOf (distancePower h (-q) a b) ≤ sampleG D → skewOf (risingTo _ b (meanOf (distancePower h (-q) a b))) ≤ sampleG D →
      meanOf (tiltLaw c a b) = sampleM D ∧ (varOf (tiltLaw c a b) < sampleV D ∧ sampleV D < widest b (sampleM D) a) ∧ AboveRising D a b ∧ AbovePower D a b := fun D _ M V k1 k2 => by
    rw [M, V]
    exact ⟨hc, ⟨gt c hc, lt⟩, Or.inl ⟨_, by rw [M]; exact h2, by rw [M, V]; exact h3, by rw [M]; exact k2⟩, ⟨h, q, ⟨Or.inl hh, hq.ne'⟩, ⟨M.symm, V.symm⟩, k1⟩⟩
  rcases le_total (skewOf (risingTo _ b (meanOf (distancePower h (-q) a b)))) (skewOf (distancePower h (-q) a b)) with k | k
  · obtain ⟨D, hw, -, ⟨M, V⟩, g⟩ := two_ages_of_law G le_rfl
    exact ⟨D, c, hw, fin D hw M V g.ge (k.trans g.ge)⟩
  · obtain ⟨D, hw, -, ⟨M, V⟩, g⟩ := two_ages_of_law P h1.le
    exact ⟨D, c, hw, fin D hw (M.trans g1) (V.trans (g2.trans h3)) (k.trans g.ge) g.ge⟩

end Power

/-- **The first bound of the list can be met**: two ages near the ends of the window. -/
theorem wide_met : ∃ (D : AgesThroughWindows Bool) (c : ℝ), D.OneWindow ((0 : ℝ) : WithBot ℝ) ((1 : ℝ) : WithTop ℝ) ∧ meanOf (tiltLaw c ((0 : ℝ) : WithBot ℝ) 1) = sampleM D ∧
    max (widest 1 (sampleM D) ((0 : ℝ) : WithBot ℝ)) (varOf (tiltLaw c ((0 : ℝ) : WithBot ℝ) 1)) ≤ sampleV D := by
  obtain ⟨D, k1, -, ⟨k3, k4⟩, -⟩ := ages_about_mean (m := 1 / 2) (s := 49 / 100) (r := 1) (b := 1) (a := ((0 : ℝ) : WithBot ℝ)) (by norm_num) one_pos (WithBot.coe_lt_coe.mpr (by norm_num)) (by
      norm_num)
  obtain ⟨c, ⟨-, hc⟩, -⟩ := one_tilt (a := ((0 : ℝ) : WithBot ℝ)) (b := 1) (m := 1 / 2) (WithBot.coe_lt_coe.mpr (by norm_num)) (by norm_num)
  refine ⟨D, c, k1, hc.trans k3.symm, ?_⟩
  have e := (((widest_or_tilt (a := ((0 : ℝ) : WithBot ℝ)) (WithBot.coe_lt_coe.mpr (by norm_num)) (by norm_num) (fun h => absurd h WithBot.coe_ne_bot) hc).1 0 rfl).2.1 (by norm_num))
  have w : widest 1 (1 / 2) ((0 : ℝ) : WithBot ℝ) = (1 - 1 / 2) ^ 2 * ((1 / 2 - 0) / (1 / 2 - 0 + 2 * (1 - 1 / 2))) := rfl
  rw [k3, k4, e, max_self, w]; norm_num

/-- **The second bound of the list can be met**, for each Gumbel. -/
theorem gumbel_ages_met {κ μ b : ℝ} {a : WithBot ℝ} (hκ : 0 < κ) (hμ : 0 < μ) (h : (openWindow a b).Nonempty) : ∃ D : AgesThroughWindows Bool, D.OneWindow a b ∧
    (meanOf (gumbelLaw κ μ a b) = sampleM D ∧ varOf (gumbelLaw κ μ a b) = sampleV D) ∧ sampleG D ≤ skewOf (gumbelLaw κ μ a b) := by
  obtain ⟨D, hw, -, ⟨M, V⟩, g⟩ := two_ages_of_law (gumbel_begins hκ hμ h) le_rfl
  exact ⟨D, hw, ⟨M.symm, V.symm⟩, g.le⟩

/-- **The third bound of the list can be met**, for each Weibull with the offset `a` and a shape below 1. -/
theorem low_ages_met {a b α β : ℝ} (hα : 0 < α) (hβ : 0 < β) (h1 : β < 1) (hab : a < b) : ∃ (D : AgesThroughWindows Bool) (c : ℝ), D.OneWindow a b ∧ meanOf (tiltLaw c a b) = sampleM D ∧
    varOf (tiltLaw c a b) < sampleV D ∧ (meanOf (lawGiven a α β a b) = sampleM D ∧ varOf (lawGiven a α β a b) = sampleV D) ∧ sampleG D < skewOf (lawGiven a α β a b) := by
  have F := weibull_early hα hβ (le_refl a) (WithTop.coe_lt_coe.mpr hab)
  obtain ⟨t, t0, t1, t2, t3⟩ := two_inside_law F
  change 1 / t - t = skewOf (lawGiven a α β a b) at t1
  have s0 := sqrt_pos.mpr F.var_pos
  have t2 := WithBot.coe_lt_coe.mp t2
  obtain ⟨t', h2, h3⟩ : ∃ t', t < t' ∧ t' < (meanOf (lawBy (offsetDens a α β) a b) - a) / √(varOf (lawBy (offsetDens a α β) a b)) := exists_between (by rw [lt_div_iff₀ s0]; linarith)
  rw [lt_div_iff₀ s0] at h3
  have inv := one_div_lt_one_div_of_lt t0 h2
  obtain ⟨D, k1, -, ⟨k3, k4⟩, k5⟩ := ages_about_mean (m := meanOf (lawBy (offsetDens a α β) a b)) (a := (a : WithBot ℝ)) (b := b) s0 (t0.trans h2) (WithBot.coe_lt_coe.mpr (by linarith)) (by
    have := mul_lt_mul_of_pos_left inv s0
    rw [mul_one_div, mul_one_div] at this; linarith)
  rw [sq_sqrt F.var_pos.le] at k4
  obtain ⟨c, ⟨-, hc⟩, -⟩ := one_tilt F.mean_inside.1 (WithTop.coe_lt_coe.mp F.mean_inside.2)
  refine ⟨D, c, k1, hc.trans k3.symm, ?_, ⟨k3.symm, k4.symm⟩, by rw [k5, ← t1]; linarith⟩
  rw [k4]; exact (spread_and_tilt hα hβ le_rfl hab hc).2.2 h1

/-- **That there is at most one answer if `V < V_T` can be met**, with one answer: for each Weibull that starts no later than the window and has a shape above 1. -/
theorem narrow_met {γ α β a b : ℝ} (hα : 0 < α) (h1 : 1 < β) (hγ : γ ≤ a) (hab : a < b) : ∃ (D : AgesThroughWindows (Unit × Bool)) (c : ℝ), D.OneWindow a b ∧ D.Answer γ α β ∧
    meanOf (tiltLaw c a b) = sampleM D ∧ sampleV D < varOf (tiltLaw c a b) := by
  have hβ : 0 < β := by linarith
  have F := weibull_early hα hβ hγ (WithTop.coe_lt_coe.mpr hab)
  obtain ⟨D, k1, -, k2⟩ := some_ages (J := Unit) hα hβ (fun _ => (a : WithBot ℝ)) (fun _ => (b : WithTop ℝ)) fun _ =>
    ⟨(WithTop.coe_le_coe.mpr hγ).trans_lt (WithTop.coe_lt_coe.mpr hab), F.some.mono (after_sub F.from_start)⟩
  obtain ⟨m, v, -⟩ := answer_numbers D k1 k2
  obtain ⟨c, ⟨-, hc⟩, -⟩ := one_tilt F.mean_inside.1 (WithTop.coe_lt_coe.mp F.mean_inside.2)
  exact ⟨D, c, k1, k2, hc.trans m, v ▸ (spread_and_tilt hα hβ hγ hab hc).1 h1⟩

end Surpyval.MeasureOffsetMomentsMet

#print axioms Surpyval.MeasureOffsetMomentsMet.before_met
#print axioms Surpyval.MeasureOffsetMomentsMet.gumbel_met
#print axioms Surpyval.MeasureOffsetMomentsMet.power_met
#print axioms Surpyval.MeasureOffsetMomentsMet.high_ages_met
#print axioms Surpyval.MeasureOffsetMomentsMet.low_ages_met
