import SurpyvalProofs.OtherMeasuresSquares

/-!
# Least squares for the Exponential and the Rayleigh

`docs/proofs/other_measures.rst`, Theorem 26. With `y` the age, or half its square, both have the chance `1 - e ^ (- r y)` of failure, with one number `r > 0`.
-/

open Set Filter Topology Real

namespace Surpyval.OtherMeasuresSquaresRate

open Surpyval.OtherMeasuresSquares

variable {n : ℕ} {w p y x : Fin n → ℝ}

/-- The sum of squares at the rate `r`. -/
noncomputable def rateLoss (w p y : Fin n → ℝ) (r : ℝ) : ℝ := ∑ i, w i * (1 - exp (-(r * y i)) - p i) ^ 2

/-- Its limit as `r` grows: the chance of failure 1 at every age above 0. -/
noncomputable def farLoss (w p y : Fin n → ℝ) : ℝ := ∑ i, w i * ((if y i = 0 then 0 else 1) - p i) ^ 2

lemma rateLoss_slope (w p y : Fin n → ℝ) (r : ℝ) : HasDerivAt (rateLoss w p y) (∑ i, w i * (2 * (1 - exp (-(r * y i)) - p i) * (y i * exp (-(r * y i))))) r := by
  unfold rateLoss
  refine HasDerivAt.fun_sum fun i _ => ?_
  have h := ((((hasDerivAt_id r).mul_const (y i)).neg.exp.const_sub 1).sub_const (p i)).pow 2
  exact (h.const_mul (w i)).congr_deriv (by simp only [id, one_mul, Pi.neg_apply]; push_cast; ring)

lemma rateLoss_cont : Continuous (rateLoss w p y) := continuous_iff_continuousAt.2 fun r => (rateLoss_slope w p y r).continuousAt

lemma rateLoss_far (hy : ∀ i, 0 ≤ y i) : Tendsto (rateLoss w p y) atTop (𝓝 (farLoss w p y)) := by
  refine tendsto_finsetSum _ fun i _ => ?_
  split_ifs with h
  · simp [h]
  · have h0 := (hy i).lt_of_ne' h
    have e : Tendsto (fun r => exp (-(r * y i))) atTop (𝓝 0) := tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const h0)
    have := (((e.const_sub 1).sub_const (p i)).pow 2).const_mul (w i)
    rwa [sub_zero] at this

/-- **Theorem 26**, for the rate and the gauge `y`. With some `y` above 0 there is a best answer if and only if some chance at such a `y` is above 0. -/
theorem rate_squares_best_iff (hP : Plotted w p) (hy : ∀ i, 0 ≤ y i) (some : ∃ i, 0 < y i) :
    (∃ r, 0 < r ∧ ∀ r', 0 < r' → rateLoss w p y r ≤ rateLoss w p y r') ↔ ∃ i, 0 < y i ∧ 0 < p i := by
  constructor
  · rintro ⟨r, r0, h⟩
    by_contra c
    push Not at c
    have z : ∀ i, 0 < y i → p i = 0 := fun i hi => le_antisymm (c i hi) (hP.low i)
    -- the sum of squares goes down to that at the rate 0
    have k : rateLoss w p y r ≤ rateLoss w p y 0 := by
      have t : Tendsto (rateLoss w p y) (𝓝[>] 0) (𝓝 (rateLoss w p y 0)) := rateLoss_cont.continuousWithinAt.tendsto
      exact ge_of_tendsto t (by filter_upwards [self_mem_nhdsWithin] with r' hr' using h r' hr')
    obtain ⟨i, hi⟩ := some
    refine absurd k (not_le.2 (Finset.sum_lt_sum (fun j _ => ?_) ⟨i, Finset.mem_univ i, ?_⟩))
    · rcases (hy j).eq_or_lt with e | e
      · simp [← e]
      · rw [z j e]; simp only [zero_mul, neg_zero, exp_zero, sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero]
        exact mul_nonneg (hP.heavy j).le (sq_nonneg _)
    · rw [z i hi]; simp only [zero_mul, neg_zero, exp_zero, sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero]
      have : 0 < 1 - exp (-(r * y i)) - 0 := by have := exp_lt_one_iff.2 (neg_neg_of_pos (mul_pos r0 hi)); linarith
      exact mul_pos (hP.heavy i) (pow_pos this 2)
  · rintro ⟨i, hi, pi⟩
    -- a rate better than 0
    have a : ∃ r, 0 < r ∧ rateLoss w p y r < rateLoss w p y 0 := by
      have D := rateLoss_slope w p y 0
      have neg : ∑ i, w i * (2 * (1 - exp (-(0 * y i)) - p i) * (y i * exp (-(0 * y i)))) < 0 := by
        have e : ∀ j, w j * (2 * (1 - exp (-(0 * y j)) - p j) * (y j * exp (-(0 * y j)))) = -(2 * (w j * (p j * y j))) := fun j => by simp; ring
        simp only [e]
        exact Finset.sum_neg' (fun j _ => neg_nonpos.2 (mul_nonneg two_pos.le (mul_nonneg (hP.heavy j).le (mul_nonneg (hP.low j) (hy j))))) ⟨i, Finset.mem_univ i, neg_neg_of_pos (mul_pos two_pos (mul_pos (hP.heavy i) (mul_pos pi hi)))⟩
      have ev := (hasDerivWithinAt_iff_tendsto_slope' (by simp : (0:ℝ) ∉ Ioi 0)).1 D.hasDerivWithinAt |>.eventually_lt_const neg
      obtain ⟨b, hs, b0⟩ := (ev.and self_mem_nhdsWithin).exists
      have b0' : 0 < b := b0
      rw [slope_def_field, sub_zero, div_neg_iff] at hs
      refine ⟨b, b0, ?_⟩
      rcases hs with h | h
      · linarith [h.2]
      · linarith [h.1]
    -- and one better than the limit
    have b : ∃ r, 0 < r ∧ rateLoss w p y r < farLoss w p y := by
      have ev : ∀ᶠ r in atTop, ∀ j, 0 < y j → exp (-(r * y j)) < 1 - p j := eventually_all.2 fun j => by
        by_cases c : 0 < y j
        · have e : Tendsto (fun r => exp (-(r * y j))) atTop (𝓝 0) := tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const c)
          exact (e.eventually_lt_const (sub_pos.2 (hP.high j))).mono fun r hr _ => hr
        · exact .of_forall fun r d => absurd d c
      obtain ⟨r, hr, r0⟩ := (ev.and (eventually_gt_atTop 0)).exists
      have one : ∀ j, 0 < y j → w j * (1 - exp (-(r * y j)) - p j) ^ 2 < w j * ((if y j = 0 then 0 else 1) - p j) ^ 2 := fun j hj => by
        rw [ite_eq_right hj.ne']
        refine mul_lt_mul_of_pos_left ?_ (hP.heavy j)
        have := hr j hj
        nlinarith [exp_pos (-(r * y j)), hP.high j]
      refine ⟨r, r0, Finset.sum_lt_sum (fun j _ => ?_) ⟨i, Finset.mem_univ i, one i hi⟩⟩
      rcases (hy j).eq_or_lt with e | e
      · simp [← e]
      · exact (one j e).le
    obtain ⟨r₁, h1, l1⟩ := a
    obtain ⟨r₂, h2, l2⟩ := b
    obtain ⟨m, m0, m1, m2⟩ : ∃ m, 0 < m ∧ rateLoss w p y m < rateLoss w p y 0 ∧ rateLoss w p y m < farLoss w p y := by
      rcases le_total (rateLoss w p y r₁) (rateLoss w p y r₂) with h | h
      · exact ⟨r₁, h1, l1, h.trans_lt l2⟩
      · exact ⟨r₂, h2, h.trans_lt l1, l2⟩
    obtain ⟨R, hR⟩ := eventually_atTop.1 ((rateLoss_far (w := w) (p := p) hy).eventually_const_lt m2)
    have mR : m ≤ max R m := le_max_right _ _
    obtain ⟨t, ht, low⟩ := (isCompact_Icc (a := (0:ℝ)) (b := max R m)).exists_isMinOn ⟨m, m0.le, mR⟩ (rateLoss_cont (w := w) (p := p) (y := y)).continuousOn
    have tm : rateLoss w p y t ≤ rateLoss w p y m := low ⟨m0.le, mR⟩
    refine ⟨t, ht.1.lt_of_ne fun e => ?_, fun r' h' => ?_⟩
    · rw [← e] at tm; linarith
    · rcases le_total r' (max R m) with h | h
      · exact low ⟨h'.le, h⟩
      · exact tm.trans (hR r' ((le_max_left _ _).trans h)).le

/-- If every plotted age is 0 the sum of squares is the same for every member, so all are best. The theorem needs an age above 0. -/
theorem all_at_zero (hy : ∀ i, y i = 0) (r r' : ℝ) : rateLoss w p y r = rateLoss w p y r' := by simp [rateLoss, hy]

/-- **Theorem 26** of other_measures.rst, for the Exponential with the rate `r`. With some plotted age above 0 there is a best answer if and only if some plotted chance at an age above 0 is above 0. -/
theorem exponential_squares_best_iff (hP : Plotted w p) (hx : ∀ i, 0 ≤ x i) (some : ∃ i, 0 < x i) :
    (∃ r, 0 < r ∧ ∀ r', 0 < r' → ∑ i, w i * (1 - exp (-(r * x i)) - p i) ^ 2 ≤ ∑ i, w i * (1 - exp (-(r' * x i)) - p i) ^ 2) ↔ ∃ i, 0 < x i ∧ 0 < p i :=
  rate_squares_best_iff hP hx some

/-- **Theorem 26** of other_measures.rst, for the Rayleigh with the scale `s`: `F = 1 - e ^ (- x ^ 2 / (2 s ^ 2))`. -/
theorem rayleigh_squares_best_iff (hP : Plotted w p) (hx : ∀ i, 0 ≤ x i) (some : ∃ i, 0 < x i) :
    (∃ s, 0 < s ∧ ∀ s', 0 < s' → ∑ i, w i * (1 - exp (-(x i ^ 2 / (2 * s ^ 2))) - p i) ^ 2 ≤ ∑ i, w i * (1 - exp (-(x i ^ 2 / (2 * s' ^ 2))) - p i) ^ 2) ↔ ∃ i, 0 < x i ∧ 0 < p i := by
  have pos : ∀ i, 0 < x i ^ 2 / 2 ↔ 0 < x i := fun i => ⟨fun h => (hx i).lt_of_ne fun e => by rw [← e] at h; simp at h, fun h => by positivity⟩
  have k := rate_squares_best_iff (y := fun i => x i ^ 2 / 2) hP (fun i => by positivity) (by obtain ⟨i, hi⟩ := some; exact ⟨i, (pos i).2 hi⟩)
  simp only [pos] at k
  rw [← k]
  have e : ∀ s, 0 < s → ∑ i, w i * (1 - exp (-(x i ^ 2 / (2 * s ^ 2))) - p i) ^ 2 = rateLoss w p (fun i => x i ^ 2 / 2) (1 / s ^ 2) := fun s hs => by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [show x i ^ 2 / (2 * s ^ 2) = 1 / s ^ 2 * (x i ^ 2 / 2) by field_simp]
  have g : ∀ r : ℝ, 0 < r → 1 / (1 / √r) ^ 2 = r := fun r hr => by rw [div_pow, sq_sqrt hr.le]; simp
  constructor
  · rintro ⟨s, hs, h⟩
    refine ⟨1 / s ^ 2, by positivity, fun r' h' => ?_⟩
    have := h (1 / √r') (by positivity)
    rwa [e s hs, e _ (by positivity), g r' h'] at this
  · rintro ⟨r, hr, h⟩
    refine ⟨1 / √r, by positivity, fun s' h' => ?_⟩
    rw [e _ (by positivity), e s' h', g r hr]
    exact h _ (by positivity)

end Surpyval.OtherMeasuresSquaresRate

#print axioms Surpyval.OtherMeasuresSquaresRate.exponential_squares_best_iff
#print axioms Surpyval.OtherMeasuresSquaresRate.rayleigh_squares_best_iff
