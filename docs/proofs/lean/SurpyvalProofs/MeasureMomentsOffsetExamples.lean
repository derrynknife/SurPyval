import SurpyvalProofs.MeasureMomentsOffsetGumbel

/-!
# Fitting the moments with an offset: that the conditions can be met

Examples for Theorem 5 of `docs/proofs/other_measures.rst`, each with a few ages.

* The Weibull: failures at 1, 2 and 3 have one that starts before the first of them (`moments_met`). One at 1, seven at 4 and one at 16 have a skewness that is high enough, but the one Weibull with their
  moments starts after the first failure, so there is no member (`starts_too_late`). One at 1 and nine at 11 have a skewness of `-8 / 3`, below `g_0`: no Weibull has their moments, with any offset
  (`skewed_too_low`). `startAt_falls`: for a mean and a variance the offset falls as the shape rises.
* The Exponential, the page's examples: failures at 2, 4 and 4, and failures at 1 and 3, have none that starts before the first of them (`two_four_four`, `one_and_three`). Failures at 1, 1 and 4 have one
  (`exponential_met`), and a Rayleigh too (`rayleigh_met`).
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.MeasureMomentsOffset

open MeasureOffsetMomentsLaw MeasureOffsetMomentsPlace MeasureOffsetMomentsSkew MeasureOffsetMomentsCurves MeasureOffsetMomentsLimits MeasureOffsetMomentsRange

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-- **The offset falls as the shape rises**, for a mean and a variance. -/
theorem startAt_falls {m v β β' : ℝ} (hv : 0 < v) (hβ : 0 < β) (h : β < β') : startAt m v β' < startAt m v β := by
  have hβ' := hβ.trans h
  rw [startAt_eq hβ, startAt_eq hβ']
  have p : 0 < 1 / β' := one_div_pos.mpr hβ'
  have q : 0 < 1 / β := one_div_pos.mpr hβ
  have w : W (1 / β') < W (1 / β) := W_mono p q (one_div_lt_one_div_of_lt hβ h)
  have := div_lt_div_of_pos_left (sqrt_pos.mpr hv) (W_above p) w
  linarith

/-- A shape on one side of another, by the skewness. -/
lemma shape_of_K {β b : ℝ} (hβ : 0 < β) (hb : 0 < b) : (K (1 / b) < K (1 / β) ↔ β < b) ∧ (K (1 / β) < K (1 / b) ↔ b < β) := by
  have p : 0 < 1 / b := one_div_pos.mpr hb
  have q : 0 < 1 / β := one_div_pos.mpr hβ
  exact ⟨(K_mono.lt_iff_lt p q).trans (one_div_lt_one_div hb hβ), (K_mono.lt_iff_lt q p).trans (one_div_lt_one_div hβ hb)⟩

/-- Three ages with their counts. -/
def threeAges (x₁ x₂ x₃ n₁ n₂ n₃ : ℝ) (h₁ : 0 < n₁) (h₂ : 0 < n₂) (h₃ : 0 < n₃) : CountedAges (Fin 3) where
  x := ![x₁, x₂, x₃]
  n := ![n₁, n₂, n₃]
  count := fun i => by fin_cases i <;> assumption

section Three

variable {x₁ x₂ x₃ n₁ n₂ n₃ m v : ℝ} (h₁ : 0 < n₁) (h₂ : 0 < n₂) (h₃ : 0 < n₃)

lemma three_mean (h : n₁ * x₁ + n₂ * x₂ + n₃ * x₃ = m * (n₁ + n₂ + n₃)) : (threeAges x₁ x₂ x₃ n₁ n₂ n₃ h₁ h₂ h₃).mean = m := by
  have : 0 < n₁ + n₂ + n₃ := by linarith
  rw [CountedAges.mean]; simp only [threeAges, Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
  rw [h]; field_simp

lemma three_var (h : n₁ * x₁ + n₂ * x₂ + n₃ * x₃ = m * (n₁ + n₂ + n₃)) (h' : n₁ * (x₁ - m) ^ 2 + n₂ * (x₂ - m) ^ 2 + n₃ * (x₃ - m) ^ 2 = v * (n₁ + n₂ + n₃)) :
    (threeAges x₁ x₂ x₃ n₁ n₂ n₃ h₁ h₂ h₃).var = v := by
  have : 0 < n₁ + n₂ + n₃ := by linarith
  rw [CountedAges.var, three_mean h₁ h₂ h₃ h]; simp only [threeAges, Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
  rw [h']; field_simp

lemma three_skew {c : ℝ} (h : n₁ * x₁ + n₂ * x₂ + n₃ * x₃ = m * (n₁ + n₂ + n₃)) (h' : n₁ * (x₁ - m) ^ 2 + n₂ * (x₂ - m) ^ 2 + n₃ * (x₃ - m) ^ 2 = v * (n₁ + n₂ + n₃))
    (h'' : n₁ * (x₁ - m) ^ 3 + n₂ * (x₂ - m) ^ 3 + n₃ * (x₃ - m) ^ 3 = c * (n₁ + n₂ + n₃)) : (threeAges x₁ x₂ x₃ n₁ n₂ n₃ h₁ h₂ h₃).skew = c / √v ^ 3 := by
  have : 0 < n₁ + n₂ + n₃ := by linarith
  rw [CountedAges.skew, three_var h₁ h₂ h₃ h h', three_mean h₁ h₂ h₃ h]; simp only [threeAges, Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
  rw [h'']; congr 1; field_simp

lemma three_first (h : x₁ ≤ x₂) (h' : x₁ ≤ x₃) : (threeAges x₁ x₂ x₃ n₁ n₂ n₃ h₁ h₂ h₃).first = x₁ := by
  refine le_antisymm (Finset.inf'_le (threeAges x₁ x₂ x₃ n₁ n₂ n₃ h₁ h₂ h₃).x (Finset.mem_univ 0)) (Finset.le_inf' _ _ fun i _ => ?_)
  fin_cases i
  exacts [le_rfl, h, h']

lemma three_not_one (h : x₁ ≠ x₃) : (threeAges x₁ x₂ x₃ n₁ n₂ n₃ h₁ h₂ h₃).NotOne := ⟨0, 2, h⟩

end Three

lemma logSkew_below_zero : logSkew < 0 := by have := (abs_lt.mp logSkew_near).2; norm_num at this ⊢; linarith

/-- The skewness of a Rayleigh is above 0. -/
lemma K_half_pos : 0 < K (1 / 2) := by
  have h : (0 : ℝ) < 1 / 2 := by norm_num
  have p := pi_gt_three
  have s0 : 0 < √π := sqrt_pos.mpr pi_pos
  have e3 : mom (power (1 / 2)) 3 = 3 * √π / 4 := by
    rw [power_gamma h, show (1 : ℝ) + ((3 : ℕ) : ℝ) * (1 / 2) = 1 / 2 + 1 + 1 by norm_num, Gamma_add_one (by norm_num), Gamma_add_one (by norm_num), Gamma_one_half_eq]; ring
  have V := rising_var (power_curve h).rising (power_pow h 2)
  rw [K, skewP, skewBy]
  refine div_pos ?_ (pow_pos (sqrt_pos.mpr V) 3)
  rw [half_power.1, half_power.2, e3, show 3 * √π / 4 - 3 * (√π / 2) * 1 + 2 * (√π / 2) ^ 3 = √π * (√π ^ 2 - 3) / 4 by ring, sq_sqrt pi_pos.le]
  have : 0 < π - 3 := by linarith
  positivity

/-- **With a member**: some Weibull that starts before the age 1 has the mean, the variance and the skewness of failures at 1, 2 and 3. -/
theorem moments_met : ∃ γ α β, 0 < α ∧ 0 < β ∧ γ < 1 ∧ (threeAges 1 2 3 1 1 1 one_pos one_pos one_pos).SameThree (offsetLaw γ α β) := by
  have hm := three_mean (x₁ := 1) (x₂ := 2) (x₃ := 3) (m := 2) one_pos one_pos one_pos (by norm_num)
  have hv := three_var (x₁ := 1) (x₂ := 2) (x₃ := 3) (m := 2) (v := 2 / 3) one_pos one_pos one_pos (by norm_num) (by norm_num)
  have hg := three_skew (x₁ := 1) (x₂ := 2) (x₃ := 3) (m := 2) (v := 2 / 3) (c := 0) one_pos one_pos one_pos (by norm_num) (by norm_num) (by norm_num)
  have hf := three_first (x₁ := 1) (x₂ := 2) (x₃ := 3) (one_pos (α := ℝ)) (one_pos (α := ℝ)) (one_pos (α := ℝ)) (by norm_num) (by norm_num)
  have k := (weibull_before_first _ (three_not_one (x₁ := 1) (x₂ := 2) (x₃ := 3) (one_pos (α := ℝ)) (one_pos (α := ℝ)) (one_pos (α := ℝ)) (by norm_num))).1
  rw [hm, hv, hg, hf, zero_div] at k
  refine k.mpr ?_
  obtain ⟨β, hβ, e⟩ := (one_shape_of_skew (g := 0)).1.mpr logSkew_below_zero
  refine ⟨β, hβ, e, ?_⟩
  have b2 : 2 < β := by
    rw [(numbers_eq one_pos hβ).2.2] at e
    exact (shape_of_K hβ two_pos).2.mp (by rw [e]; exact K_half_pos)
  refine (startAt_falls (by norm_num) two_pos b2).trans ?_
  have p4 : 0 < 4 - π := by linarith [pi_lt_four]
  rw [startAt_eq two_pos, W_half, ← sqrt_div' _ (by have := pi_pos; positivity)]
  have : 1 < √(2 / 3 / ((4 - π) / π)) := by
    rw [lt_sqrt (by norm_num), one_pow, lt_div_iff₀ (by have := pi_pos; positivity), one_mul, div_lt_iff₀ pi_pos]
    linarith [pi_gt_three]
  linarith

/-- **Without one, though the equations have a solution**: the only Weibull with the mean 5, the variance 16 and the skewness 35 / 16 of one failure at 1, seven at 4 and one at 16 starts after the age 1. -/
theorem starts_too_late : (∃! p : ℝ × ℝ × ℝ, 0 < p.2.1 ∧ 0 < p.2.2 ∧ (threeAges 1 4 16 1 7 1 one_pos (by norm_num) one_pos).SameThree (offsetLaw p.1 p.2.1 p.2.2)) ∧
    ∀ γ α β, 0 < α → 0 < β → (threeAges 1 4 16 1 7 1 one_pos (by norm_num) one_pos).SameThree (offsetLaw γ α β) → 1 < γ := by
  have h7 : (0 : ℝ) < 7 := by norm_num
  have hm := three_mean (x₁ := 1) (x₂ := 4) (x₃ := 16) (m := 5) one_pos h7 one_pos (by norm_num)
  have hv := three_var (x₁ := 1) (x₂ := 4) (x₃ := 16) (m := 5) (v := 16) one_pos h7 one_pos (by norm_num) (by norm_num)
  have hg := three_skew (x₁ := 1) (x₂ := 4) (x₃ := 16) (m := 5) (v := 16) (c := 140) one_pos h7 one_pos (by norm_num) (by norm_num) (by norm_num)
  have r : √(16 : ℝ) = 4 := by rw [show (16 : ℝ) = 4 ^ 2 by norm_num, sqrt_sq (by norm_num)]
  rw [r] at hg
  have N := three_not_one (x₁ := 1) (x₂ := 4) (x₃ := 16) (one_pos (α := ℝ)) h7 (one_pos (α := ℝ)) (by norm_num)
  refine ⟨(weibull_of_ages _ N).1 (by rw [hg]; exact logSkew_below_zero.trans (by norm_num)), fun γ α β hα hβ h => ?_⟩
  rw [CountedAges.SameThree, hm, hv, hg] at h
  obtain ⟨e, rfl⟩ := (weibull_three_moments (by norm_num)).2.2 γ α β hα hβ h
  have b1 : β < 1 := by
    rw [(numbers_eq one_pos hβ).2.2] at e
    exact (shape_of_K hβ one_pos).1.mp (by rw [e, one_div_one, K_one]; norm_num)
  refine lt_of_eq_of_lt ?_ (startAt_falls (by norm_num) hβ b1)
  rw [startAt_eq one_pos, one_div_one, W_one, r]; norm_num

/-- **Without a solution**: no Weibull has the mean 10, the variance 9 and the skewness `-8 / 3` of one failure at 1 and nine at 11, with any offset. -/
theorem skewed_too_low : ¬∃ γ α β, 0 < α ∧ 0 < β ∧ (threeAges 1 11 11 1 8 1 one_pos (by norm_num) one_pos).SameThree (offsetLaw γ α β) := by
  have h8 : (0 : ℝ) < 8 := by norm_num
  have hg := three_skew (x₁ := 1) (x₂ := 11) (x₃ := 11) (m := 10) (v := 9) (c := -72) one_pos h8 one_pos (by norm_num) (by norm_num) (by norm_num)
  have r : √(9 : ℝ) = 3 := by rw [show (9 : ℝ) = 3 ^ 2 by norm_num, sqrt_sq (by norm_num)]
  refine (weibull_of_ages _ (three_not_one (x₁ := 1) (x₂ := 11) (x₃ := 11) (one_pos (α := ℝ)) h8 (one_pos (α := ℝ)) (by norm_num))).2 ?_
  rw [hg, r]
  have := (abs_lt.mp logSkew_near).1
  norm_num at this ⊢; linarith

/-- **The page's first example**: the only Exponential with the mean and the variance of failures at 2, 4 and 4 starts after the age 2. -/
theorem two_four_four : ¬∃ γ lam, 0 < lam ∧ γ < 2 ∧ meanOf (exponentialAt γ lam) = (threeAges 2 4 4 1 1 1 one_pos one_pos one_pos).mean ∧
    varOf (exponentialAt γ lam) = (threeAges 2 4 4 1 1 1 one_pos one_pos one_pos).var := by
  have hm := three_mean (x₁ := 2) (x₂ := 4) (x₃ := 4) (m := 10 / 3) one_pos one_pos one_pos (by norm_num)
  have hv := three_var (x₁ := 2) (x₂ := 4) (x₃ := 4) (m := 10 / 3) (v := 8 / 9) one_pos one_pos one_pos (by norm_num) (by norm_num)
  have hf := three_first (x₁ := 2) (x₂ := 4) (x₃ := 4) (one_pos (α := ℝ)) (one_pos (α := ℝ)) (one_pos (α := ℝ)) (by norm_num) (by norm_num)
  have k := (exponential_before_first _ (three_not_one (x₁ := 2) (x₂ := 4) (x₃ := 4) (one_pos (α := ℝ)) (one_pos (α := ℝ)) (one_pos (α := ℝ)) (by norm_num))).2
  rw [hf] at k
  rw [k, hm, hv, not_lt]
  have : √(8 / 9 : ℝ) ≤ 1 := sqrt_le_one.mpr (by norm_num)
  linarith

/-- One failure at 1 and one at 3. -/
def oneAndThree : CountedAges (Fin 2) := ⟨![1, 3], ![1, 1], fun i => by fin_cases i <;> exact one_pos⟩

/-- **The page's second example**: the only Exponential with the mean and the variance of failures at 1 and 3 starts at the first failure itself. -/
theorem one_and_three (γ lam : ℝ) (h : 0 < lam) : meanOf (exponentialAt γ lam) = oneAndThree.mean ∧ varOf (exponentialAt γ lam) = oneAndThree.var ↔ γ = 1 ∧ lam = 1 := by
  have hm : oneAndThree.mean = 2 := by simp [CountedAges.mean, oneAndThree, Fin.sum_univ_two]; norm_num
  have hv : oneAndThree.var = 1 := by rw [CountedAges.var, hm]; simp [oneAndThree, Fin.sum_univ_two]; norm_num
  rw [hm, hv, (exponential_two_moments one_pos).1 γ lam h, sqrt_one]; norm_num

/-- **With a member**: failures at 1, 1 and 4 have the mean 2 and the variance 2, and the Exponential with these starts at `2 - √2`, before the age 1. -/
theorem exponential_met : ∃ γ lam, 0 < lam ∧ γ < 1 ∧ meanOf (exponentialAt γ lam) = (threeAges 1 1 4 1 1 1 one_pos one_pos one_pos).mean ∧
    varOf (exponentialAt γ lam) = (threeAges 1 1 4 1 1 1 one_pos one_pos one_pos).var := by
  have hm := three_mean (x₁ := 1) (x₂ := 1) (x₃ := 4) (m := 2) one_pos one_pos one_pos (by norm_num)
  have hv := three_var (x₁ := 1) (x₂ := 1) (x₃ := 4) (m := 2) (v := 2) one_pos one_pos one_pos (by norm_num) (by norm_num)
  have hf := three_first (x₁ := 1) (x₂ := 1) (x₃ := 4) (one_pos (α := ℝ)) (one_pos (α := ℝ)) (one_pos (α := ℝ)) (by norm_num) (by norm_num)
  have k := (exponential_before_first _ (three_not_one (x₁ := 1) (x₂ := 1) (x₃ := 4) (one_pos (α := ℝ)) (one_pos (α := ℝ)) (one_pos (α := ℝ)) (by norm_num))).2
  rw [hf] at k
  rw [k, hm, hv]
  have : 1 < √(2 : ℝ) := by rw [lt_sqrt (by norm_num)]; norm_num
  linarith

/-- The Rayleigh with these starts before the age 1 too. -/
theorem rayleigh_met : ∃ γ σ, 0 < σ ∧ γ < 1 ∧ meanOf (rayleighAt γ σ) = (threeAges 1 1 4 1 1 1 one_pos one_pos one_pos).mean ∧
    varOf (rayleighAt γ σ) = (threeAges 1 1 4 1 1 1 one_pos one_pos one_pos).var := by
  have hm := three_mean (x₁ := 1) (x₂ := 1) (x₃ := 4) (m := 2) one_pos one_pos one_pos (by norm_num)
  have hv := three_var (x₁ := 1) (x₂ := 1) (x₃ := 4) (m := 2) (v := 2) one_pos one_pos one_pos (by norm_num) (by norm_num)
  have hf := three_first (x₁ := 1) (x₂ := 1) (x₃ := 4) (one_pos (α := ℝ)) (one_pos (α := ℝ)) (one_pos (α := ℝ)) (by norm_num) (by norm_num)
  have k := (rayleigh_before_first _ (three_not_one (x₁ := 1) (x₂ := 1) (x₃ := 4) (one_pos (α := ℝ)) (one_pos (α := ℝ)) (one_pos (α := ℝ)) (by norm_num))).2
  rw [hf] at k
  rw [k, hm, hv]
  have p4 : 0 < 4 - π := by linarith [pi_lt_four]
  have : 1 < √(2 * π / (4 - π)) := by rw [lt_sqrt (by norm_num), one_pow, lt_div_iff₀ p4]; linarith [pi_gt_three]
  linarith

end Surpyval.MeasureMomentsOffset

#print axioms Surpyval.MeasureMomentsOffset.moments_met
#print axioms Surpyval.MeasureMomentsOffset.starts_too_late
#print axioms Surpyval.MeasureMomentsOffset.skewed_too_low
#print axioms Surpyval.MeasureMomentsOffset.exponential_met
