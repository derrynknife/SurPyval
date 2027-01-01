import SurpyvalProofs.MeasureOffsetMomentsRange

/-!
# One late entry: which ages have a Weibull with an offset with their mean, spread and skewness

Theorem 4 of `docs/proofs/moments_offset_windows.rst`. Every unit is seen through `(a, ∞)` with a finite `a`. `HasThree γ α β a m v g` says that the Weibull with the offset `γ`, the scale `α` and the
shape `β` has the mean `m`, the variance `v` and the skewness `g` given this window. `W t` and `K t` are the standard deviation over the mean and the skewness of a Weibull with the shape `1 / t`
(`whole_weibull`), and `t_r` is the one number with `W t_r = r`, `r = √v / (m - a)` (`one_ratio`).

* `entry_low` (part 1, `r < 1`), `entry_high` (part 2, `r > 1`), `entry_one` (part 3, `r = 1`) and `entry_after` (part 4).
* `low_answers` and `high_answers`: what this says of the answers of a sample, with that an offset has to be below the first failure.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.MeasureOffsetMomentsEntry

open MeasureOffsetMomentsLaw MeasureOffsetMomentsPlace MeasureOffsetMomentsSkew MeasureOffsetMomentsCurves MeasureOffsetMomentsLimits MeasureOffsetMomentsRange MeasureOffsetMomentsWindow

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-- The mean `m`, the variance `v` and the skewness `g` given the window `(a, ∞)`. -/
def HasThree (γ α β a m v g : ℝ) : Prop := meanOf (lawGiven γ α β a ⊤) = m ∧ varOf (lawGiven γ α β a ⊤) = v ∧ skewOf (lawGiven γ α β a ⊤) = g

/-! ## The laws -/

section Laws

variable {γ α β a m v g : ℝ}

lemma sees_entry (γ a : ℝ) : Sees γ a ⊤ := ⟨WithTop.coe_lt_top γ, a + 1, WithBot.coe_lt_coe.mpr (lt_add_one a), le_top⟩

/-- The mean, the variance and the skewness of `c + d R S`. -/
lemma line_numbers {R κ : ℝ → ℝ} (C : Curve R κ) (i : Integrable (fun s => R s ^ 3) expo) (c : ℝ) {d : ℝ} (hd : 0 < d) :
    meanOf (expo.map fun s => c + d * R s) = c + d * mom R 1 ∧ varOf (expo.map fun s => c + d * R s) = d ^ 2 * (mom R 2 - mom R 1 ^ 2) ∧
      skewOf (expo.map fun s => c + d * R s) = skewP R := by
  have i2 := pow_lower C.meas (show 2 ≤ 3 by norm_num) i
  have m := (C.meas.const_mul d).const_add c
  have r : Rising fun s => c + d * R s := ⟨m, continuousOn_const.add (continuousOn_const.mul C.rising.cont), fun s hs s' hs' l => by
    have := mul_lt_mul_of_pos_left (C.rising.mono hs hs' l) hd
    change c + d * R s < c + d * R s'; linarith⟩
  obtain ⟨e1, e2, e3⟩ := mom_line C.meas c d i
  have j : Integrable (fun s => (c + d * R s) ^ 3) expo := by
    have i1 := pow_lower C.meas (show 1 ≤ 3 by norm_num) i
    have e : ∀ s, (c + d * R s) ^ 3 = c ^ 3 + 3 * c ^ 2 * d * R s ^ 1 + 3 * c * d ^ 2 * R s ^ 2 + d ^ 3 * R s ^ 3 := fun s => by ring
    simp only [e]
    exact (((integrable_const _).add (i1.const_mul _)).add (i2.const_mul _)).add (i.const_mul _)
  obtain ⟨f1, f2⟩ := line_three c (m₃ := mom R 3) hd (rising_var C.rising i2)
  refine ⟨(mean_of_map m).trans e1, ?_, ?_⟩
  · rw [var_of_map m (pow_lower m (show 2 ≤ 3 by norm_num) j), e1, e2, f1]
  · rw [skew_of_map m j, e1, e2, e3, f2]; rfl

/-- **The law after the entry**, for an offset before it: the page's `X - a = A R_{w,t}(S)`. -/
theorem before_law (hα : 0 < α) (hβ : 0 < β) (hγ : γ < a) :
    lawGiven γ α β a ⊤ = expo.map fun s => a + (a - γ) * bend ((α / (a - γ)) ^ β) (1 / β) s := by
  have A : 0 < a - γ := by linarith
  rw [law_by_exponential hα hβ (sees_entry γ a)]
  refine Measure.map_congr ?_
  filter_upwards [expo_after] with s hs
  have w0 : 0 < (α / (a - γ)) ^ β := rpow_pos_of_pos (div_pos hα A) _
  have h0 : 0 < ((a - γ) / α) ^ β := rpow_pos_of_pos (div_pos A hα) _
  have e : ((a - γ) / α) ^ β * (α / (a - γ)) ^ β = 1 := by rw [← mul_rpow (div_pos A hα).le (div_pos hα A).le, div_mul_div_cancel₀ hα.ne', div_self A.ne', one_rpow]
  rw [place_endless, show hazardAt γ α β a = ((a - γ) / α) ^ β from hazard_after hγ, show ((a - γ) / α) ^ β + s = ((a - γ) / α) ^ β * (1 + (α / (a - γ)) ^ β * s) by
    rw [mul_add, mul_one, ← mul_assoc, e, one_mul], mul_rpow h0.le (inner_pos w0.le hs).le, ← rpow_mul (div_pos A hα).le, mul_one_div_cancel hβ.ne', rpow_one, bend]
  field_simp
  ring

/-- For an offset at the entry or later it is the whole Weibull. -/
theorem after_law {a : WithBot ℝ} (hα : 0 < α) (hβ : 0 < β) (hγ : a ≤ (γ : WithBot ℝ)) (ha : (span a ⊤).Nonempty) :
    lawGiven γ α β a ⊤ = expo.map fun s => γ + α * power (1 / β) s := by
  rw [law_by_exponential hα hβ ⟨WithTop.coe_lt_top γ, ha⟩]
  exact congrArg (fun f => expo.map f) (funext fun s => place_whole hγ hα hβ s)

/-- **`W` and `K` are those of a Weibull with the shape `1 / t`**, whatever its scale; the mean is that from the offset. -/
theorem whole_weibull (γ : ℝ) {α t : ℝ} (hα : 0 < α) (ht : 0 < t) : √(varOf (lawGiven γ α (1 / t) ⊥ ⊤)) / (meanOf (lawGiven γ α (1 / t) ⊥ ⊤) - γ) = W t ∧
    skewOf (lawGiven γ α (1 / t) ⊥ ⊤) = K t := by
  have hne : (span ⊥ ⊤).Nonempty := ⟨0, WithBot.bot_lt_coe 0, le_top⟩
  rw [after_law hα (one_div_pos.mpr ht) bot_le hne, one_div_one_div]
  obtain ⟨e1, e2, e3⟩ := line_numbers (power_curve ht) (power_pow ht 3) γ hα
  refine ⟨?_, e3⟩
  rw [e1, e2, add_sub_cancel_left, sqrt_mul (by positivity), sqrt_sq hα.le]
  exact mul_div_mul_left _ _ hα.ne'

/-- By the moments: the three numbers say the same as the first three moments. -/
lemma three_iff {μ : Measure ℝ} [IsProbabilityMeasure μ] (i : Integrable (fun x : ℝ => x ^ 3) μ) {M₁ M₂ M₃ : ℝ} (hv : 0 < M₂ - M₁ ^ 2) :
    (meanOf μ = M₁ ∧ varOf μ = M₂ - M₁ ^ 2 ∧ skewOf μ = skewBy M₁ M₂ M₃) ↔ ∫ x, x ^ 1 ∂μ = M₁ ∧ ∫ x, x ^ 2 ∂μ = M₂ ∧ ∫ x, x ^ 3 ∂μ = M₃ := by
  have i2 := lower_moment (show 2 ≤ 3 by norm_num) i
  have e1 : ∫ x, x ^ 1 ∂μ = meanOf μ := by simp [meanOf]
  have n := (pow_pos (sqrt_pos.mpr hv) 3).ne'
  have s : skewOf μ = (∫ x, x ^ 3 ∂μ - 3 * meanOf μ * ∫ x, x ^ 2 ∂μ + 2 * meanOf μ ^ 3) / √(varOf μ) ^ 3 := by rw [skewOf, third_by_moments i]
  rw [e1, s, var_by_moments i2]
  constructor
  · rintro ⟨h1, h2, h3⟩
    rw [h1] at h2 h3
    have h2' : ∫ x, x ^ 2 ∂μ = M₂ := by linarith
    rw [h2', skewBy, div_left_inj₀ n] at h3
    exact ⟨h1, h2', by linarith⟩
  · rintro ⟨h1, h2, h3⟩
    rw [h1, h2, h3]; exact ⟨rfl, rfl, rfl⟩
where
  lower_moment {μ : Measure ℝ} [IsProbabilityMeasure μ] {j k : ℕ} (hjk : j ≤ k) (h : Integrable (fun x : ℝ => x ^ k) μ) : Integrable (fun x : ℝ => x ^ j) μ :=
    MeasureOffsetMomentsTurns.lower_moment hjk h

/-- Two with the same three numbers have the same three moments. -/
lemma same_three {γ' α' β' : ℝ} (hα : 0 < α) (hβ : 0 < β) (hα' : 0 < α') (hβ' : 0 < β') (hv : 0 < v) (h : HasThree γ α β a m v g) (h' : HasThree γ' α' β' a m v g) :
    SameMoments γ α β γ' α' β' a ⊤ := by
  have s1 := sees_entry γ a
  have s2 := sees_entry γ' a
  have p1 := law_is_probability hα hβ s1
  have p2 := law_is_probability hα' hβ' s2
  have i1 := moment_finite hα hβ s1 3
  have i2 := moment_finite hα' hβ' s2 3
  have e : v = (v + m ^ 2) - m ^ 2 := by ring
  have t : g = skewBy m (v + m ^ 2) (g * √v ^ 3 + 3 * m * (v + m ^ 2) - 2 * m ^ 3) := by
    have := (pow_pos (sqrt_pos.mpr hv) 3).ne'
    rw [skewBy, ← e]; field_simp; ring
  have a1 := (three_iff i1 (M₁ := m) (M₂ := v + m ^ 2) (M₃ := g * √v ^ 3 + 3 * m * (v + m ^ 2) - 2 * m ^ 3) (by linarith)).mp ⟨h.1, h.2.1.trans e, h.2.2.trans t⟩
  have a2 := (three_iff i2 (M₁ := m) (M₂ := v + m ^ 2) (M₃ := g * √v ^ 3 + 3 * m * (v + m ^ 2) - 2 * m ^ 3) (by linarith)).mp ⟨h'.1, h'.2.1.trans e, h'.2.2.trans t⟩
  intro k k1 k3
  rw [moment_is_of_law hα hβ s1, moment_is_of_law hα' hβ' s2]
  interval_cases k
  · exact a1.1.trans a2.1.symm
  · exact a1.2.1.trans a2.2.1.symm
  · exact a1.2.2.trans a2.2.2.symm

end Laws

/-! ## The equations -/

section Equations

variable {a m v g : ℝ} (hm : a < m) (hv : 0 < v)

include hm hv

lemma ratio_pos : 0 < √v / (m - a) := div_pos (sqrt_pos.mpr hv) (by linarith)

/-- With an offset before the entry. -/
lemma entry_before_iff {γ α β : ℝ} (hα : 0 < α) (hβ : 0 < β) (hγ : γ < a) : HasThree γ α β a m v g ↔
    a - γ = (m - a) / mom (bend ((α / (a - γ)) ^ β) (1 / β)) 1 ∧ spread (bend ((α / (a - γ)) ^ β) (1 / β)) = √v / (m - a) ∧ skewP (bend ((α / (a - γ)) ^ β) (1 / β)) = g := by
  have A : 0 < a - γ := by linarith
  have w0 : 0 < (α / (a - γ)) ^ β := rpow_pos_of_pos (div_pos hα A) _
  have t0 := one_div_pos.mpr hβ
  have C := bend_curve w0 t0
  obtain ⟨e1, e2, e3⟩ := line_numbers C (bend_pow w0 t0 3) a A
  have M := C.mean_pos (bend_pow w0 t0 2)
  have V := rising_var C.rising (bend_pow w0 t0 2)
  rw [HasThree, before_law hα hβ hγ, e1, e2, e3, spread]
  generalize bend ((α / (a - γ)) ^ β) (1 / β) = R at M V ⊢
  have S := sqrt_pos.mpr V
  have d : 0 < m - a := by linarith
  rw [← and_assoc, ← and_assoc]
  refine and_congr_left fun _ => ?_
  have k : a + (a - γ) * mom R 1 = m ↔ a - γ = (m - a) / mom R 1 := by rw [eq_div_iff M.ne']; constructor <;> intro <;> linarith
  rw [k]
  refine and_congr_right fun q => ?_
  have q' : m - a = (a - γ) * mom R 1 := by rw [q]; field_simp
  have j : √v / (m - a) = (√v / (a - γ)) / mom R 1 := by rw [q', div_div]
  rw [j, div_left_inj₀ M.ne', eq_div_iff A.ne']
  constructor
  · intro h; rw [← h, sqrt_mul (by positivity), sqrt_sq A.le]; ring
  · intro h
    have := congrArg (fun x => x ^ 2) h
    simp only [mul_pow, sq_sqrt V.le, sq_sqrt hv.le] at this; linarith

/-- **Each pair `w, t` is such a law.** -/
lemma before_exists : (∃ γ α β, γ < a ∧ 0 < α ∧ 0 < β ∧ HasThree γ α β a m v g) ↔ ∃ w t, 0 < w ∧ 0 < t ∧ spread (bend w t) = √v / (m - a) ∧ skewP (bend w t) = g := by
  constructor
  · rintro ⟨γ, α, β, hγ, hα, hβ, h⟩
    exact ⟨_, _, rpow_pos_of_pos (div_pos hα (by linarith)) _, one_div_pos.mpr hβ, ((entry_before_iff hm hv hα hβ hγ).mp h).2⟩
  · rintro ⟨w, t, hw, ht, h1, h2⟩
    have M := (bend_curve hw ht).mean_pos (bend_pow hw ht 2)
    have A : 0 < (m - a) / mom (bend w t) 1 := div_pos (by linarith) M
    have α0 : 0 < (m - a) / mom (bend w t) 1 * w ^ t := mul_pos A (rpow_pos_of_pos hw _)
    have hγ : a - (m - a) / mom (bend w t) 1 < a := by linarith
    refine ⟨a - (m - a) / mom (bend w t) 1, (m - a) / mom (bend w t) 1 * w ^ t, 1 / t, hγ, α0, one_div_pos.mpr ht, (entry_before_iff hm hv α0 (one_div_pos.mpr ht) hγ).mpr ?_⟩
    rw [sub_sub_cancel, mul_div_cancel_left₀ _ A.ne', ← rpow_mul hw.le, mul_one_div_cancel ht.ne', rpow_one, one_div_one_div]
    exact ⟨rfl, h1, h2⟩

omit hm in
/-- With an offset at the entry or later. -/
lemma after_iff {γ α β : ℝ} (hα : 0 < α) (hβ : 0 < β) (hγ : a ≤ γ) : HasThree γ α β a m v g ↔
    K (1 / β) = g ∧ α * √(mom (power (1 / β)) 2 - mom (power (1 / β)) 1 ^ 2) = √v ∧ γ = m - √v / W (1 / β) := by
  have t0 := one_div_pos.mpr hβ
  have C := power_curve t0
  obtain ⟨e1, e2, e3⟩ := line_numbers C (power_pow t0 3) γ hα
  have M := C.mean_pos (power_pow t0 2)
  have V := rising_var C.rising (power_pow t0 2)
  rw [HasThree, after_law hα hβ (WithBot.coe_le_coe.mpr hγ) (sees_entry γ a).2, e1, e2, e3, K, W, spread]
  generalize power (1 / β) = R at M V ⊢
  have S := sqrt_pos.mpr V
  have k : α ^ 2 * (mom R 2 - mom R 1 ^ 2) = v ↔ α * √(mom R 2 - mom R 1 ^ 2) = √v := by
    constructor
    · intro h; rw [← h, sqrt_mul (by positivity), sqrt_sq hα.le]
    · intro h
      have := congrArg (fun x => x ^ 2) h
      simpa only [mul_pow, sq_sqrt V.le, sq_sqrt hv.le] using this
  rw [k]
  constructor
  · rintro ⟨h1, h2, h3⟩
    refine ⟨h3, h2, ?_⟩
    rw [← h2, ← h1]; field_simp; ring
  · rintro ⟨h3, h2, h1⟩
    refine ⟨?_, h2, h3⟩
    rw [h1, ← h2]; field_simp; ring

/-- In 1 and 2 it is the only one before the entry. -/
theorem entry_unique {γ α β γ' α' β' : ℝ} (hγ : γ < a) (hα : 0 < α) (hβ : 0 < β) (hγ' : γ' < a) (hα' : 0 < α') (hβ' : 0 < β') (h : HasThree γ α β a m v g)
    (h' : HasThree γ' α' β' a m v g) (hne : √v / (m - a) ≠ 1) : (γ, α, β) = (γ', α', β') := by
  have s1 := sees_entry γ a
  have s2 := sees_entry γ' a
  have b1 : β ≠ 1 := fun q => by
    subst q
    obtain ⟨-, k, -⟩ := (entry_before_iff hm hv hα one_pos hγ).mp h
    have w1 : 0 < (α / (a - γ)) ^ (1 : ℝ) := rpow_pos_of_pos (div_pos hα (by linarith)) _
    have := (one_spread_range w1 (one_div_pos.mpr one_pos)).mpr (show (1 : ℝ) / 1 = 1 by norm_num)
    exact hne (k.symm.trans this)
  have b2 : β' ≠ 1 := fun q => by
    subst q
    obtain ⟨-, k, -⟩ := (entry_before_iff hm hv hα' one_pos hγ').mp h'
    have w1 : 0 < (α' / (a - γ')) ^ (1 : ℝ) := rpow_pos_of_pos (div_pos hα' (by linarith)) _
    have := (one_spread_range w1 (one_div_pos.mpr one_pos)).mpr (show (1 : ℝ) / 1 = 1 by norm_num)
    exact hne (k.symm.trans this)
  by_contra q
  rcases le_total γ γ' with r | r
  · exact b1 (both_before hα hβ hα' hβ' r s2.1 s2.2 (same_three hα hβ hα' hβ' hv h h') q (WithBot.coe_le_coe.mpr hγ'.le)).1.1
  · exact b2 (both_before hα' hβ' hα hβ r s1.1 s1.2 (same_three hα' hβ' hα hβ hv h' h) (Ne.symm q) (WithBot.coe_le_coe.mpr hγ.le)).1.1

/-! ## Theorem 4 -/

/-- **Theorem 4, part 1**. For `r < 1`: the skewness `G_r` of `log (1 + w S)`, with the one `w > 0` for which its spread is `r`, is below `K t_r`. Some Weibull with an offset before the entry has the
three numbers if and only if `G_r < g < K t_r`, and its shape is above 1. -/
theorem entry_low {tr wG : ℝ} (hr : √v / (m - a) < 1) (t0 : 0 < tr) (hW : W tr = √v / (m - a)) (w0 : 0 < wG) (hG : spread (logRun wG) = √v / (m - a)) :
    skewP (logRun wG) < K tr ∧ ((∃ γ α β, γ < a ∧ 0 < α ∧ 0 < β ∧ HasThree γ α β a m v g) ↔ skewP (logRun wG) < g ∧ g < K tr) ∧
      ∀ γ α β, γ < a → 0 < α → 0 < β → HasThree γ α β a m v g → 1 < β := by
  obtain ⟨h1, h2⟩ := low_skew_range hr t0 hW w0 hG
  refine ⟨h1, (before_exists hm hv).trans (h2 g), fun γ α β hγ hα hβ h => ?_⟩
  obtain ⟨-, k, -⟩ := (entry_before_iff hm hv hα hβ hγ).mp h
  by_contra q
  have w1 : 0 < (α / (a - γ)) ^ β := rpow_pos_of_pos (div_pos hα (by linarith)) _
  rcases (not_lt.mp q).eq_or_lt with q | q
  · have := (one_spread_range w1 (one_div_pos.mpr hβ)).mpr (by rw [q]; norm_num)
    linarith
  · have := (spread_sides w1 (one_div_pos.mpr hβ)).2 ((one_lt_div hβ).mpr q)
    linarith

/-- **Theorem 4, part 2**. For `r > 1`: `K t_r` is below the skewness `P_r` of `exp (w S) - 1` with `w = (r ^ 2 - 1) / (2 r ^ 2)`, which is that of the page for `w < 1/3` (`exp_skew`) and is infinite
else (`exp_cube_infinite`). Some Weibull with an offset before the entry has the three numbers if and only if `K t_r < g < P_r`, and its shape is below 1. -/
theorem entry_high {tr : ℝ} (hr : 1 < √v / (m - a)) (t0 : 0 < tr) (hW : W tr = √v / (m - a)) :
    (lomaxAt (√v / (m - a)) < 1 / 3 → K tr < skewP (expRun (lomaxAt (√v / (m - a))))) ∧
      ((∃ γ α β, γ < a ∧ 0 < α ∧ 0 < β ∧ HasThree γ α β a m v g) ↔ K tr < g ∧ (lomaxAt (√v / (m - a)) < 1 / 3 → g < skewP (expRun (lomaxAt (√v / (m - a)))))) ∧
      ∀ γ α β, γ < a → 0 < α → 0 < β → HasThree γ α β a m v g → β < 1 := by
  obtain ⟨h1, h2⟩ := high_skew_range hr t0 hW
  refine ⟨h1, (before_exists hm hv).trans (h2 g), fun γ α β hγ hα hβ h => ?_⟩
  obtain ⟨-, k, -⟩ := (entry_before_iff hm hv hα hβ hγ).mp h
  by_contra q
  have w1 : 0 < (α / (a - γ)) ^ β := rpow_pos_of_pos (div_pos hα (by linarith)) _
  rcases (not_lt.mp q).eq_or_lt with q | q
  · have := (one_spread_range w1 (one_div_pos.mpr hβ)).mpr (by rw [← q]; norm_num)
    linarith
  · have := (spread_sides w1 (one_div_pos.mpr hβ)).1 ((div_lt_one hβ).mpr q)
    linarith

/-- **Theorem 4, part 3**. For `r = 1`: some Weibull with an offset before the entry has the three numbers if and only if `g = 2`; and then those that do are the Exponentials with the scale `√v`, with any
offset before the entry. -/
theorem entry_one (hr : √v / (m - a) = 1) : ((∃ γ α β, γ < a ∧ 0 < α ∧ 0 < β ∧ HasThree γ α β a m v g) ↔ g = 2) ∧
    (g = 2 → ∀ γ α β, γ < a → 0 < α → 0 < β → (HasThree γ α β a m v g ↔ β = 1 ∧ α = √v)) := by
  have d : 0 < m - a := by linarith
  have e : √v = m - a := by rwa [div_eq_one_iff_eq d.ne'] at hr
  have all : ∀ γ α β, γ < a → 0 < α → 0 < β → (HasThree γ α β a m v g ↔ g = 2 ∧ β = 1 ∧ α = √v) := fun γ α β hγ hα hβ => by
    have A : 0 < a - γ := by linarith
    have w1 : 0 < (α / (a - γ)) ^ β := rpow_pos_of_pos (div_pos hα A) _
    have M1 : ∀ w, mom (bend w 1) 1 = w := fun w => by
      rw [bend_one, mom_times, power_gamma one_pos, show Gamma (1 + ((1 : ℕ) : ℝ) * 1) = 1 by norm_num]; ring
    rw [entry_before_iff hm hv hα hβ hγ, hr]
    constructor
    · rintro ⟨k1, k2, k3⟩
      have t1 := (one_spread_range w1 (one_div_pos.mpr hβ)).mp k2
      have b1 : β = 1 := by rw [div_eq_one_iff_eq hβ.ne'] at t1; exact t1.symm
      subst b1
      rw [t1] at k1 k3
      rw [skew_one w1] at k3
      rw [M1, rpow_one, eq_div_iff (div_pos hα A).ne', mul_div_cancel₀ _ A.ne'] at k1
      exact ⟨k3.symm, rfl, k1.trans e.symm⟩
    · rintro ⟨rfl, rfl, h⟩
      rw [div_one, M1, rpow_one, eq_div_iff (div_pos hα A).ne', mul_div_cancel₀ _ A.ne']
      exact ⟨h.trans e, spread_one (div_pos hα A), skew_one (div_pos hα A)⟩
  refine ⟨⟨fun ⟨γ, α, β, h1, h2, h3, h⟩ => ((all γ α β h1 h2 h3).mp h).1, fun h => ?_⟩, fun h γ α β h1 h2 h3 => ?_⟩
  · exact ⟨a - 1, √v, 1, by linarith, sqrt_pos.mpr hv, one_pos, (all _ _ _ (by linarith) (sqrt_pos.mpr hv) one_pos).mpr ⟨h, rfl, rfl⟩⟩
  · rw [all γ α β h1 h2 h3]; exact ⟨fun q => q.2, fun q => ⟨h, q⟩⟩

/-- **Theorem 4, part 4**. Some Weibull with an offset at the entry or later has the three numbers if and only if `K t_r ≤ g`, and then just one. Its shape is `1 / t` with `K t = g` and its offset
`m - √v / W t`, which is the entry just for `g = K t_r`. -/
theorem entry_after {tr : ℝ} (t0 : 0 < tr) (hW : W tr = √v / (m - a)) :
    ((∃ γ α β, a ≤ γ ∧ 0 < α ∧ 0 < β ∧ HasThree γ α β a m v g) ↔ K tr ≤ g) ∧
      (K tr ≤ g → ∃! p : ℝ × ℝ × ℝ, a ≤ p.1 ∧ 0 < p.2.1 ∧ 0 < p.2.2 ∧ HasThree p.1 p.2.1 p.2.2 a m v g) ∧
      ∀ γ α β, a ≤ γ → 0 < α → 0 < β → HasThree γ α β a m v g → K (1 / β) = g ∧ γ = m - √v / W (1 / β) ∧ (γ = a ↔ g = K tr) := by
  have d : 0 < m - a := by linarith
  have s0 := sqrt_pos.mpr hv
  have off : ∀ {t : ℝ}, 0 < t → (a ≤ m - √v / W t ↔ tr ≤ t) := fun {t} ht => by
    rw [← W_mono.le_iff_le t0 ht, hW, div_le_iff₀ d, le_sub_comm, div_le_iff₀ (W_above ht), mul_comm]
  have ex : K tr ≤ g → ∃ γ α β, a ≤ γ ∧ 0 < α ∧ 0 < β ∧ HasThree γ α β a m v g := fun h => by
    obtain ⟨t, h1, h2⟩ := K_reaches t0 h
    have ht := t0.trans_le h1
    have V := sqrt_pos.mpr (rising_var (power_curve ht).rising (power_pow ht 2))
    refine ⟨m - √v / W t, √v / √(mom (power t) 2 - mom (power t) 1 ^ 2), 1 / t, (off ht).mpr h1, div_pos s0 V, one_div_pos.mpr ht,
      (after_iff hv (div_pos s0 V) (one_div_pos.mpr ht) ((off ht).mpr h1)).mpr ?_⟩
    rw [one_div_one_div]
    exact ⟨h2, div_mul_cancel₀ _ V.ne', rfl⟩
  have uq : ∀ γ α β γ' α' β', a ≤ γ → 0 < α → 0 < β → HasThree γ α β a m v g → a ≤ γ' → 0 < α' → 0 < β' → HasThree γ' α' β' a m v g → (γ, α, β) = (γ', α', β') := by
    intro γ α β γ' α' β' h1 h2 h3 h h1' h2' h3' h'
    obtain ⟨k1, k2, k3⟩ := (after_iff hv h2 h3 h1).mp h
    obtain ⟨k1', k2', k3'⟩ := (after_iff hv h2' h3' h1').mp h'
    have e : 1 / β = 1 / β' := K_mono.injOn (one_div_pos.mpr h3) (one_div_pos.mpr h3') (k1.trans k1'.symm)
    have V := sqrt_pos.mpr (rising_var (power_curve (one_div_pos.mpr h3')).rising (power_pow (one_div_pos.mpr h3') 2))
    have e' : β = β' := by simpa using e
    rw [e] at k2 k3
    rw [k3, k3', e', mul_right_cancel₀ V.ne' (k2.trans k2'.symm)]
  have gives : ∀ γ α β, a ≤ γ → 0 < α → 0 < β → HasThree γ α β a m v g → K (1 / β) = g ∧ γ = m - √v / W (1 / β) ∧ (γ = a ↔ g = K tr) := by
    intro γ α β h1 h2 h3 h
    obtain ⟨k1, k2, k3⟩ := (after_iff hv h2 h3 h1).mp h
    have ht := one_div_pos.mpr h3
    refine ⟨k1, k3, ?_⟩
    constructor
    · intro q
      have : W (1 / β) = W tr := by
        rw [hW, eq_div_iff d.ne']
        have : √v / W (1 / β) = m - a := by linarith
        rw [div_eq_iff (W_above ht).ne'] at this; linarith
      have e : 1 / β = tr := W_mono.injOn ht t0 this
      rw [← k1, e]
    · intro q
      have : 1 / β = tr := K_mono.injOn ht t0 (k1.trans q)
      rw [k3, this, hW, div_div_eq_mul_div, mul_div_cancel_left₀ _ s0.ne']; ring
  refine ⟨⟨fun ⟨γ, α, β, h1, h2, h3, h⟩ => ?_, ex⟩, fun h => ?_, gives⟩
  · obtain ⟨k1, k3, -⟩ := gives γ α β h1 h2 h3 h
    rw [← k1]
    exact K_mono.monotoneOn t0 (one_div_pos.mpr h3) ((off (one_div_pos.mpr h3)).mp (k3 ▸ h1))
  · obtain ⟨γ, α, β, h1, h2, h3, h⟩ := ex h
    exact ⟨(γ, α, β), ⟨h1, h2, h3, h⟩, fun ⟨γ', α', β'⟩ ⟨h1', h2', h3', h'⟩ => uq _ _ _ _ _ _ h1' h2' h3' h' h1 h2 h3 h⟩

end Equations

/-! ## The answers of a sample -/

section Sample

variable {ι : Type*} [Fintype ι] [Nonempty ι] (D : AgesThroughWindows ι) {a : ℝ}

/-- The mean of the ages. -/
noncomputable def sampleM : ℝ := (∑ i, D.n i * D.x i) / ∑ i, D.n i

/-- Their variance. -/
noncomputable def sampleV : ℝ := (∑ i, D.n i * (D.x i - sampleM D) ^ 2) / ∑ i, D.n i

/-- Their skewness. -/
noncomputable def sampleG : ℝ := ((∑ i, D.n i * (D.x i - sampleM D) ^ 3) / ∑ i, D.n i) / √(sampleV D) ^ 3

/-- The spread of the time since the entry over its mean. -/
noncomputable def sampleR (a : ℝ) : ℝ := √(sampleV D) / (sampleM D - a)

lemma sample_by_totals : sampleM D = D.total 1 / ∑ i, D.n i ∧ sampleV D = D.total 2 / (∑ i, D.n i) - (D.total 1 / ∑ i, D.n i) ^ 2 ∧
    sampleG D = skewBy (D.total 1 / ∑ i, D.n i) (D.total 2 / ∑ i, D.n i) (D.total 3 / ∑ i, D.n i) := by
  have N := (number_pos D).ne'
  have e1 : sampleM D = D.total 1 / ∑ i, D.n i := by simp [sampleM, AgesThroughWindows.total]
  have e2 : ∑ i, D.n i * (D.x i - sampleM D) ^ 2 = D.total 2 - 2 * sampleM D * D.total 1 + sampleM D ^ 2 * ∑ i, D.n i := by
    simp only [AgesThroughWindows.total, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have e3 : ∑ i, D.n i * (D.x i - sampleM D) ^ 3 = D.total 3 - 3 * sampleM D * D.total 2 + 3 * sampleM D ^ 2 * D.total 1 - sampleM D ^ 3 * ∑ i, D.n i := by
    simp only [AgesThroughWindows.total, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have v : sampleV D = D.total 2 / (∑ i, D.n i) - (D.total 1 / ∑ i, D.n i) ^ 2 := by rw [sampleV, e2, e1]; field_simp; ring
  refine ⟨e1, v, ?_⟩
  rw [sampleG, e3, v, skewBy, e1]
  congr 1
  field_simp
  ring

/-- Ages that are not all the same have a variance above 0. -/
lemma sample_spread (h : ∃ i j, D.x i ≠ D.x j) : 0 < sampleV D := by
  refine div_pos ?_ (number_pos D)
  obtain ⟨i, j, hij⟩ := h
  obtain ⟨k, hk⟩ : ∃ k, D.x k ≠ sampleM D := by
    by_contra q
    push Not at q
    exact hij ((q i).trans (q j).symm)
  exact Finset.sum_pos' (fun i _ => mul_nonneg (D.weight i).le (sq_nonneg _)) ⟨k, Finset.mem_univ k, mul_pos (D.weight k) (pow_pos_of_ne_zero (sub_ne_zero.mpr hk))⟩
where
  pow_pos_of_ne_zero {x : ℝ} (h : x ≠ 0) : 0 < x ^ 2 := by positivity

/-- The mean is after the entry. -/
lemma sample_after (hw : D.OneWindow a ⊤) : a < sampleM D := by
  have f : ∀ i, a < D.x i := fun i => WithBot.coe_lt_coe.mp ((hw i).1 ▸ D.after i)
  rw [sampleM, lt_div_iff₀ (number_pos D), Finset.mul_sum]
  exact Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun i _ => by rw [mul_comm]; exact mul_lt_mul_of_pos_left (f i) (D.weight i)

/-- **An answer is a member with the mean, the variance and the skewness of the ages.** -/
theorem answer_iff (hw : D.OneWindow a ⊤) (hv : 0 < sampleV D) (γ α β : ℝ) :
    D.Answer γ α β ↔ D.Member γ α β ∧ HasThree γ α β a (sampleM D) (sampleV D) (sampleG D) := by
  refine and_congr_right fun ⟨_, hα, hβ⟩ => ?_
  have s := sees_entry γ a
  have p := law_is_probability hα hβ s
  have N := (number_pos D).ne'
  obtain ⟨e1, e2, e3⟩ := sample_by_totals D
  rw [HasThree, e1, e2, e3, three_iff (moment_finite hα hβ s 3) (e2 ▸ hv)]
  have k : ∀ k : ℕ, D.total k = D.expected γ α β k ↔ ∫ x, x ^ k ∂lawGiven γ α β a ⊤ = D.total k / ∑ i, D.n i := fun k => by
    rw [expected_one D hw, moment_is_of_law hα hβ s, eq_div_iff N]
    constructor <;> intro h <;> linarith
  constructor
  · intro h; exact ⟨(k 1).mp (h 1 le_rfl (by norm_num)), (k 2).mp (h 2 (by norm_num) (by norm_num)), (k 3).mp (h 3 (by norm_num) le_rfl)⟩
  · rintro ⟨h1, h2, h3⟩ j j1 j3
    interval_cases j
    exacts [(k 1).mpr h1, (k 2).mpr h2, (k 3).mpr h3]

lemma before_member (hw : D.OneWindow a ⊤) {γ : ℝ} (h : γ ≤ a) (i : ι) : γ < D.x i := h.trans_lt (WithBot.coe_lt_coe.mp ((hw i).1 ▸ D.after i))

/-- The answers with an offset at the entry or later: one if `K t_r ≤ g` and its offset `m - √v / W t`, with `K t = g`, is below the first failure; else none. -/
theorem after_answers (hw : D.OneWindow a ⊤) (hv : 0 < sampleV D) {tr t : ℝ} (t0 : 0 < tr) (hW : W tr = sampleR D a) (ht : 0 < t) (hK : K t = sampleG D) :
    (∃ γ α β, a ≤ γ ∧ D.Answer γ α β) ↔ K tr ≤ sampleG D ∧ ∀ i, sampleM D - √(sampleV D) / W t < D.x i := by
  obtain ⟨h1, -, h3⟩ := entry_after (g := sampleG D) (sample_after D hw) hv t0 hW
  have same : ∀ {β}, 0 < β → K (1 / β) = sampleG D → 1 / β = t := fun {β} hβ h => K_mono.injOn (one_div_pos.mpr hβ) ht (h.trans hK.symm)
  constructor
  · rintro ⟨γ, α, β, hγ, h⟩
    obtain ⟨⟨m1, hα, hβ⟩, h⟩ := (answer_iff D hw hv γ α β).mp h
    obtain ⟨k1, k2, -⟩ := h3 γ α β hγ hα hβ h
    rw [same hβ k1] at k2
    exact ⟨h1.mp ⟨γ, α, β, hγ, hα, hβ, h⟩, fun i => k2 ▸ m1 i⟩
  · rintro ⟨h, hi⟩
    obtain ⟨γ, α, β, hγ, hα, hβ, h⟩ := h1.mpr h
    obtain ⟨k1, k2, -⟩ := h3 γ α β hγ hα hβ h
    rw [same hβ k1] at k2
    exact ⟨γ, α, β, hγ, (answer_iff D hw hv γ α β).mpr ⟨⟨fun i => k2 ▸ hi i, hα, hβ⟩, h⟩⟩

/-- **Theorem 4, the answers for `r < 1`**: one before the entry if and only if `G_r < g < K t_r`, and it is then the only answer; an answer if `G_r < g ≤ K t_r`; none if `g ≤ G_r`. -/
theorem low_answers (hw : D.OneWindow a ⊤) (hv : 0 < sampleV D) {tr wG : ℝ} (hr : sampleR D a < 1) (t0 : 0 < tr) (hW : W tr = sampleR D a) (w0 : 0 < wG)
    (hG : spread (logRun wG) = sampleR D a) :
    ((∃ γ α β, γ < a ∧ D.Answer γ α β) ↔ skewP (logRun wG) < sampleG D ∧ sampleG D < K tr) ∧
      (skewP (logRun wG) < sampleG D → sampleG D < K tr → ∃! p : ℝ × ℝ × ℝ, D.Answer p.1 p.2.1 p.2.2) ∧
      (skewP (logRun wG) < sampleG D → sampleG D ≤ K tr → ∃ γ α β, D.Answer γ α β) ∧ (sampleG D ≤ skewP (logRun wG) → ¬∃ γ α β, D.Answer γ α β) := by
  have hm := sample_after D hw
  obtain ⟨g1, g2, g3⟩ := entry_low (g := sampleG D) hm hv hr t0 hW w0 hG
  obtain ⟨a1, a2, a3⟩ := entry_after (g := sampleG D) hm hv t0 hW
  have B : (∃ γ α β, γ < a ∧ D.Answer γ α β) ↔ skewP (logRun wG) < sampleG D ∧ sampleG D < K tr := by
    rw [← g2]
    constructor
    · rintro ⟨γ, α, β, hγ, h⟩
      obtain ⟨⟨-, hα, hβ⟩, h⟩ := (answer_iff D hw hv γ α β).mp h
      exact ⟨γ, α, β, hγ, hα, hβ, h⟩
    · rintro ⟨γ, α, β, hγ, hα, hβ, h⟩
      exact ⟨γ, α, β, hγ, (answer_iff D hw hv γ α β).mpr ⟨⟨before_member D hw hγ.le, hα, hβ⟩, h⟩⟩
  refine ⟨B, fun h1 h2 => ?_, fun h1 h2 => ?_, fun h => ?_⟩
  · obtain ⟨γ, α, β, hγ, h⟩ := B.mpr ⟨h1, h2⟩
    have h0 := (answer_iff D hw hv γ α β).mp h
    have b1 := g3 γ α β hγ h0.1.2.1 h0.1.2.2 h0.2
    exact ⟨(γ, α, β), h, fun ⟨γ', α', β'⟩ h' => high_shape_only D hw h (Or.inl b1) γ' α' β' h'⟩
  · rcases h2.eq_or_lt with h2 | h2
    · obtain ⟨γ, α, β, hγ, hα, hβ, h⟩ := a1.mpr h2.ge
      obtain ⟨-, -, k⟩ := a3 γ α β hγ hα hβ h
      exact ⟨γ, α, β, (answer_iff D hw hv γ α β).mpr ⟨⟨before_member D hw (k.mpr h2).le, hα, hβ⟩, h⟩⟩
    · obtain ⟨γ, α, β, -, h⟩ := B.mpr ⟨h1, h2⟩
      exact ⟨γ, α, β, h⟩
  · rintro ⟨γ, α, β, h'⟩
    rcases lt_or_ge γ a with q | q
    · exact absurd (B.mp ⟨γ, α, β, q, h'⟩).1 (not_lt.mpr h)
    · obtain ⟨⟨-, hα, hβ⟩, h'⟩ := (answer_iff D hw hv γ α β).mp h'
      exact absurd (a1.mp ⟨γ, α, β, q, hα, hβ, h'⟩) (not_le.mpr (h.trans_lt g1))

/-- **Theorem 4, the answers for `r > 1`**: one before the entry if and only if `K t_r < g < P_r`, and the only one there; none if `g < K t_r`; and if `K t_r < g < P_r` and the offset of part 4 is below
the first failure, just two. -/
theorem high_answers (hw : D.OneWindow a ⊤) (hv : 0 < sampleV D) {tr : ℝ} (hr : 1 < sampleR D a) (t0 : 0 < tr) (hW : W tr = sampleR D a) :
    ((∃ γ α β, γ < a ∧ D.Answer γ α β) ↔ K tr < sampleG D ∧ (lomaxAt (sampleR D a) < 1 / 3 → sampleG D < skewP (expRun (lomaxAt (sampleR D a))))) ∧
      (∀ γ α β γ' α' β', γ < a → D.Answer γ α β → γ' < a → D.Answer γ' α' β' → (γ, α, β) = (γ', α', β')) ∧
      (sampleG D < K tr → ¬∃ γ α β, D.Answer γ α β) ∧
      (∀ t, 0 < t → K t = sampleG D → K tr < sampleG D → (lomaxAt (sampleR D a) < 1 / 3 → sampleG D < skewP (expRun (lomaxAt (sampleR D a)))) → (∀ i, sampleM D - √(sampleV D) / W t < D.x i) →
        ∃ p q : ℝ × ℝ × ℝ, p.1 < a ∧ a < q.1 ∧ ∀ γ α β, D.Answer γ α β ↔ (γ, α, β) = p ∨ (γ, α, β) = q) := by
  have hm := sample_after D hw
  obtain ⟨g1, g2, g3⟩ := entry_high (g := sampleG D) hm hv hr t0 hW
  obtain ⟨a1, a2, a3⟩ := entry_after (g := sampleG D) hm hv t0 hW
  have B : (∃ γ α β, γ < a ∧ D.Answer γ α β) ↔ K tr < sampleG D ∧ (lomaxAt (sampleR D a) < 1 / 3 → sampleG D < skewP (expRun (lomaxAt (sampleR D a)))) := by
    refine Iff.trans ?_ g2
    constructor
    · rintro ⟨γ, α, β, hγ, h⟩
      obtain ⟨⟨-, hα, hβ⟩, h⟩ := (answer_iff D hw hv γ α β).mp h
      exact ⟨γ, α, β, hγ, hα, hβ, h⟩
    · rintro ⟨γ, α, β, hγ, hα, hβ, h⟩
      exact ⟨γ, α, β, hγ, (answer_iff D hw hv γ α β).mpr ⟨⟨before_member D hw hγ.le, hα, hβ⟩, h⟩⟩
  have U : ∀ γ α β γ' α' β', γ < a → D.Answer γ α β → γ' < a → D.Answer γ' α' β' → (γ, α, β) = (γ', α', β') := fun γ α β γ' α' β' hγ h hγ' h' => by
    obtain ⟨⟨-, hα, hβ⟩, h⟩ := (answer_iff D hw hv γ α β).mp h
    obtain ⟨⟨-, hα', hβ'⟩, h'⟩ := (answer_iff D hw hv γ' α' β').mp h'
    exact entry_unique hm hv hγ hα hβ hγ' hα' hβ' h h' (ne_of_gt hr)
  refine ⟨B, U, fun h => ?_, fun t ht hK h1 h2 hi => ?_⟩
  · rintro ⟨γ, α, β, h'⟩
    rcases lt_or_ge γ a with q | q
    · exact absurd (B.mp ⟨γ, α, β, q, h'⟩).1 (not_lt.mpr h.le)
    · obtain ⟨⟨-, hα, hβ⟩, h'⟩ := (answer_iff D hw hv γ α β).mp h'
      exact absurd (a1.mp ⟨γ, α, β, q, hα, hβ, h'⟩) (not_le.mpr h)
  · obtain ⟨γ₁, α₁, β₁, k1, k2⟩ := B.mpr ⟨h1, h2⟩
    obtain ⟨γ₂, α₂, β₂, j1, j2⟩ := (after_answers D hw hv t0 hW ht hK).mpr ⟨h1.le, hi⟩
    have later : ∀ γ α β, a ≤ γ → D.Answer γ α β → γ ≠ a := fun γ α β hγ h => by
      obtain ⟨⟨-, hα, hβ⟩, h⟩ := (answer_iff D hw hv γ α β).mp h
      exact fun q => h1.ne' ((a3 γ α β hγ hα hβ h).2.2.mp q)
    refine ⟨(γ₁, α₁, β₁), (γ₂, α₂, β₂), k1, lt_of_le_of_ne j1 (later _ _ _ j1 j2).symm, fun γ α β => ⟨fun h => ?_, ?_⟩⟩
    · rcases lt_or_ge γ a with q | q
      · exact Or.inl (U _ _ _ _ _ _ q h k1 k2)
      · right
        obtain ⟨⟨-, hα, hβ⟩, h⟩ := (answer_iff D hw hv γ α β).mp h
        obtain ⟨⟨-, hα', hβ'⟩, h'⟩ := (answer_iff D hw hv γ₂ α₂ β₂).mp j2
        exact (a2 h1.le).unique (y₁ := (γ, α, β)) (y₂ := (γ₂, α₂, β₂)) ⟨q, hα, hβ, h⟩ ⟨j1, hα', hβ', h'⟩
    · rintro (h | h) <;> (simp only [Prod.mk.injEq] at h; obtain ⟨rfl, rfl, rfl⟩ := h; assumption)

end Sample

end Surpyval.MeasureOffsetMomentsEntry

#print axioms Surpyval.MeasureOffsetMomentsEntry.before_law
#print axioms Surpyval.MeasureOffsetMomentsEntry.whole_weibull
#print axioms Surpyval.MeasureOffsetMomentsEntry.entry_low
#print axioms Surpyval.MeasureOffsetMomentsEntry.entry_high
#print axioms Surpyval.MeasureOffsetMomentsEntry.entry_one
#print axioms Surpyval.MeasureOffsetMomentsEntry.entry_after
#print axioms Surpyval.MeasureOffsetMomentsEntry.low_answers
#print axioms Surpyval.MeasureOffsetMomentsEntry.high_answers
