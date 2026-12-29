import SurpyvalProofs.LogisticPeaksTaylor

/-!
# A ceiling outside the boxes, and the whole of it

Theorems 5, 6, 7 and 8 of `docs/proofs/logistic_peaks.rst`: bounds for a small `b`, for a large one, and beside the boxes, for a log-likelihood written out; and, for the log-likelihood of the rows, that with bounds below the fit on parts that cover all members there is a best answer, and no
member is `ε` or more above the fit.
-/

open Real Set Filter Topology

namespace Surpyval.LogisticPeaksEdges

open LogisticPeaksRows LogisticPeaksOneShape LogisticPeaksCurves LogisticPeaksCeiling LogisticPeaksTaylor

set_option linter.unusedSectionVars false

variable {ι : Type*} [Fintype ι]

/-- `C`, the sum of the `c`. -/
noncomputable def allC (W : WholeForm ι) : ℝ := ∑ y ∈ W.A, W.c y

/-! ## Theorem 5 -/

/-- `L(b d) ≤ log b + log d`. -/
lemma logGap_le {b d : ℝ} (hb : 0 < b) (hd : 0 < d) : logGap (b * d) ≤ log b + log d := by
  rw [← log_mul hb.ne' hd.ne']
  have h0 : 0 < b * d := mul_pos hb hd
  have h1 : exp (-(b * d)) < 1 := exp_lt_one_iff.mpr (by linarith)
  exact log_le_log (by linarith) (by linarith [add_one_le_exp (-(b * d))])

/-- `-L(b e) ≤ -log b - log e + b e / 2`. -/
lemma neg_logGap_le {b e : ℝ} (hb : 0 < b) (he : 0 < e) : -logGap (b * e) ≤ -log b - log e + b * e / 2 := by
  have h0 : 0 < b * e := mul_pos hb he
  have h1 : 1 - exp (-(b * e)) = exp (-(b * e / 2)) * (2 * sinh (b * e / 2)) := by
    rw [sinh_eq, exp_neg, exp_neg]
    have : exp (b * e) = exp (b * e / 2) * exp (b * e / 2) := by rw [← exp_add]; ring_nf
    rw [this]; have := exp_pos (b * e / 2); field_simp
  have h2 : b * e ≤ 2 * sinh (b * e / 2) := by linarith [self_le_sinh_iff.mpr (by linarith : 0 ≤ b * e / 2)]
  have h3 : log (b * e) ≤ log (2 * sinh (b * e / 2)) := log_le_log h0 h2
  have h4 : 2 * sinh (b * e / 2) ≠ 0 := by linarith
  unfold logGap
  rw [h1, log_mul (exp_pos _).ne' h4, log_exp]
  rw [log_mul hb.ne' he.ne'] at h3
  linarith

/-- The slope of `s` is between 0 and 1. -/
lemma soft_shift (t u : ℝ) : |soft t - soft u| ≤ |t - u| := by
  have h1 := soft_tangent t u
  have h2 := soft_tangent u t
  have m1 := sig_mem t
  have m2 := sig_mem u
  rw [abs_le]
  rcases le_total t u with h | h
  · rw [abs_of_nonpos (by linarith)]; constructor <;> nlinarith
  · rw [abs_of_nonneg (by linarith)]; constructor <;> nlinarith

/-- `V a - C s(a)` is at most `V log(V / C) + (C - V) log((C - V) / C)`, with `0 log 0 = 0`, and 0 with `C = 0`: that is how Lean's `log 0 = 0` and `x / 0 = 0` read it. -/
lemma share_bound {V C : ℝ} (hV : 0 ≤ V) (hC : V ≤ C) (a : ℝ) : V * a - C * soft a ≤ V * log (V / C) + (C - V) * log ((C - V) / C) := by
  -- `a = log S - log(1 - S)` and `s(a) = - log(1 - S)`
  obtain ⟨m1, m2⟩ := sig_mem a
  have e1 : soft a = -log (1 - sig a) := by
    have : 1 - sig a = 1 / (1 + exp a) := by rw [sig_eq]; have := exp_pos a; field_simp; ring
    rw [this, one_div, log_inv, neg_neg]; rfl
  have e2 : a = log (sig a) - log (1 - sig a) := by
    have h1 : log (sig a) = a - soft a := by rw [sig_eq, log_div (exp_pos a).ne' (by positivity), log_exp]; rfl
    rw [h1, e1]; ring
  rcases eq_or_lt_of_le (hV.trans hC) with h0 | h0
  · have : V = 0 := le_antisymm (h0 ▸ hC) hV
    simp [this, ← h0]
  set s := sig a
  have key : ∀ (v t : ℝ), 0 ≤ v → 0 < t → v * log t ≤ v * log (v / C) + (C * t - v) := by
    intro v t hv ht
    rcases eq_or_lt_of_le hv with h | h
    · subst h; simp; positivity
    · have h1 := log_le_sub_one_of_pos (show 0 < C * t / v by positivity)
      rw [show C * t / v = t / (v / C) by field_simp, log_div ht.ne' (by positivity)] at h1
      have h2 := mul_le_mul_of_nonneg_left h1 hv
      have : v * (t / (v / C) - 1) = C * t - v := by field_simp
      linarith
  have k1 := key V s hV m1
  have k2 := key (C - V) (1 - s) (by linarith) (by linarith)
  have : V * a - C * soft a = V * log s + (C - V) * log (1 - s) := by
    rw [e1]; nth_rewrite 1 [e2]; ring
  rw [this]; linarith

/-- The bound of Theorem 5. -/
noncomputable def smallBound (W : WholeForm ι) (b0 : ℝ) : ℝ :=
  (W.N + ∑ i, W.m i - ∑ i, W.w i) * log b0 + ∑ i, W.m i * log (W.d i) - ∑ i, W.w i * log (W.e i) + W.V * log (W.V / allC W) + (allC W - W.V) * log ((allC W - W.V) / allC W) +
    b0 * (1 / 2 * ∑ i, W.w i * W.e i + |W.V1| + ∑ y ∈ W.A, |W.c y * y|)

/-- **Theorem 5** of logistic_peaks.rst (small `b`). For `0 < b ≤ b0 ≤ 1` and every `a` the log-likelihood is at most `smallBound`. -/
theorem logisticPeaks_small {W : WholeForm ι} (hF : W.Fair) {b b0 : ℝ} (hb : 0 < b) (hb0 : b ≤ b0) (_h1 : b0 ≤ 1) (a : ℝ) : W.val b a ≤ smallBound W b0 := by
  have i1 : ∑ i, W.m i * logGap (b * W.d i) ≤ (∑ i, W.m i) * log b + ∑ i, W.m i * log (W.d i) := by
    rw [Finset.sum_mul, ← Finset.sum_add_distrib]
    exact Finset.sum_le_sum fun i _ => (mul_le_mul_of_nonneg_left (logGap_le hb (hF.d i)) (hF.m i)).trans (le_of_eq (by ring))
  have i2 : -∑ i, W.w i * logGap (b * W.e i) ≤ -(∑ i, W.w i) * log b - ∑ i, W.w i * log (W.e i) + b * (1 / 2 * ∑ i, W.w i * W.e i) := by
    have : ∑ i, W.w i * -logGap (b * W.e i) ≤ ∑ i, (W.w i * -log b - W.w i * log (W.e i) + b * (1 / 2) * (W.w i * W.e i)) :=
      Finset.sum_le_sum fun i _ => (mul_le_mul_of_nonneg_left (neg_logGap_le hb (hF.e i)) (hF.w i)).trans (le_of_eq (by ring))
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.mul_sum] at this
    simp only [mul_neg, Finset.sum_neg_distrib] at this
    linarith
  have i3 : -∑ y ∈ W.A, W.c y * soft (a - b * y) ≤ -(allC W * soft a) + b * ∑ y ∈ W.A, |W.c y * y| := by
    unfold allC
    rw [Finset.sum_mul, Finset.mul_sum, ← Finset.sum_neg_distrib, ← Finset.sum_neg_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun y _ => ?_
    have h1 := soft_shift a (a - b * y)
    rw [show a - (a - b * y) = b * y by ring, abs_mul, abs_of_pos hb] at h1
    have h2 : W.c y * (soft a - soft (a - b * y)) ≤ |W.c y| * (b * |y|) := (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_left h1 (abs_nonneg _))
    rw [abs_mul]; linarith
  have i4 : -(b * W.V1) ≤ b * |W.V1| := by nlinarith [neg_abs_le W.V1]
  have i5 := share_bound hF.V hF.C a
  have i6 : (W.N + ∑ i, W.m i - ∑ i, W.w i) * log b ≤ (W.N + ∑ i, W.m i - ∑ i, W.w i) * log b0 := mul_le_mul_of_nonneg_left (log_le_log hb hb0) hF.K
  have hX : 0 ≤ 1 / 2 * ∑ i, W.w i * W.e i + |W.V1| + ∑ y ∈ W.A, |W.c y * y| := by
    have h1 : 0 ≤ ∑ i, W.w i * W.e i := Finset.sum_nonneg fun i _ => mul_nonneg (hF.w i) (hF.e i).le
    have h2 : 0 ≤ ∑ y ∈ W.A, |W.c y * y| := Finset.sum_nonneg fun y _ => abs_nonneg _
    have := abs_nonneg W.V1
    linarith
  have i7 := mul_le_mul_of_nonneg_right hb0 hX
  unfold WholeForm.val smallBound
  unfold allC at i3 i5 ⊢
  linarith

/-! ## Theorem 6 -/

/-- `T(u) = V u - V_1 - Σ c max(u - y, 0)`. -/
noncomputable def drop (W : WholeForm ι) (u : ℝ) : ℝ := W.V * u - W.V1 - ∑ y ∈ W.A, W.c y * max (u - y) 0

/-- `T` is at most its highest value at the ages. -/
lemma drop_le {W : WholeForm ι} (hF : W.Fair) (hA : W.A.Nonempty) {τ : ℝ} (hτ : ∀ y ∈ W.A, drop W y ≤ τ) (u : ℝ) : drop W u ≤ τ := by
  classical
  by_cases h1 : ∃ y ∈ W.A, y ≤ u
  · -- the last age before `u`
    obtain ⟨p, hp, hpm⟩ := Finset.exists_max_image (W.A.filter (· ≤ u)) id (by obtain ⟨y, hy, h⟩ := h1; exact ⟨y, Finset.mem_filter.mpr ⟨hy, h⟩⟩)
    obtain ⟨hpA, hpu⟩ := Finset.mem_filter.mp hp
    by_cases h2 : ∃ y ∈ W.A, u < y
    · obtain ⟨q, hq, hqm⟩ := Finset.exists_min_image (W.A.filter (u < ·)) id (by obtain ⟨y, hy, h⟩ := h2; exact ⟨y, Finset.mem_filter.mpr ⟨hy, h⟩⟩)
      obtain ⟨hqA, hqu⟩ := Finset.mem_filter.mp hq
      have hpq : 0 < q - p := by linarith
      -- `T` is linear between them
      have e : (q - p) * drop W u = (q - u) * drop W p + (u - p) * drop W q := by
        have es : (q - p) * ∑ y ∈ W.A, W.c y * max (u - y) 0 = (q - u) * ∑ y ∈ W.A, W.c y * max (p - y) 0 + (u - p) * ∑ y ∈ W.A, W.c y * max (q - y) 0 := by
          rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun y hy => ?_
          by_cases h : y ≤ u
          · have hyp : y ≤ p := hpm y (Finset.mem_filter.mpr ⟨hy, h⟩)
            rw [max_eq_left (by linarith), max_eq_left (by linarith), max_eq_left (by linarith)]; ring
          · have hyq : q ≤ y := hqm y (Finset.mem_filter.mpr ⟨hy, not_le.mp h⟩)
            rw [max_eq_right (by linarith), max_eq_right (by linarith), max_eq_right (by linarith)]; ring
        unfold drop
        linear_combination -es
      have h3 := mul_le_mul_of_nonneg_left (hτ p hpA) (by linarith : 0 ≤ q - u)
      have h4 := mul_le_mul_of_nonneg_left (hτ q hqA) (by linarith : 0 ≤ u - p)
      have h5 : (q - p) * drop W u ≤ (q - p) * τ := by rw [e]; linarith
      exact le_of_mul_le_mul_left h5 hpq
    · push Not at h2
      have hall : ∀ y ∈ W.A, y ≤ p := fun y hy => hpm y (Finset.mem_filter.mpr ⟨hy, h2 y hy⟩)
      have e : ∀ t, p ≤ t → drop W t = (W.V - allC W) * t + ∑ y ∈ W.A, W.c y * y - W.V1 := fun t ht => by
        have : ∑ y ∈ W.A, W.c y * max (t - y) 0 = allC W * t - ∑ y ∈ W.A, W.c y * y := by
          unfold allC; rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
          exact Finset.sum_congr rfl fun y hy => by rw [max_eq_left (by linarith [hall y hy])]; ring
        unfold drop; rw [this]; ring
      refine le_trans ?_ (hτ p hpA)
      rw [e u hpu, e p le_rfl]
      have := hF.C
      unfold allC
      nlinarith
  · push Not at h1
    obtain ⟨q, hq, hqm⟩ := Finset.exists_min_image W.A id hA
    have e : ∀ t, (∀ y ∈ W.A, t ≤ y) → drop W t = W.V * t - W.V1 := fun t ht => by
      unfold drop
      rw [Finset.sum_eq_zero fun y hy => by rw [max_eq_right (by linarith [ht y hy]), mul_zero], sub_zero]
    refine le_trans ?_ (hτ q hq)
    rw [e u fun y hy => (h1 y hy).le, e q hqm]
    have := mul_le_mul_of_nonneg_left (h1 q hq).le hF.V
    linarith

lemma soft_bounds (t : ℝ) : max t 0 ≤ soft t ∧ soft t ≤ max t 0 + log 2 := by
  unfold soft
  have h := exp_pos t
  constructor
  · refine max_le ?_ (log_nonneg (by linarith))
    exact (le_log_iff_exp_le (by linarith)).mpr (by linarith)
  · have : 1 + exp t ≤ exp (max t 0) * 2 := by
      have h1 : exp t ≤ exp (max t 0) := exp_le_exp.mpr (le_max_left _ _)
      have h2 : 1 ≤ exp (max t 0) := one_le_exp (le_max_right _ _)
      linarith
    refine (log_le_log (by linarith) this).trans ?_
    rw [log_mul (exp_pos _).ne' two_ne_zero, log_exp]

lemma logGap_neg {t : ℝ} (ht : 0 < t) : logGap t ≤ 0 := by
  have : exp (-t) < 1 := exp_lt_one_iff.mpr (by linarith)
  exact log_nonpos (by linarith) (by linarith [exp_pos (-t)])

lemma logGap_mono {s t : ℝ} (hs : 0 < s) (h : s ≤ t) : logGap s ≤ logGap t := by
  have : exp (-s) < 1 := exp_lt_one_iff.mpr (by linarith)
  exact log_le_log (by linarith) (by linarith [exp_le_exp.mpr (neg_le_neg h)])

/-- The bound of Theorem 6. -/
noncomputable def largeBound (W : WholeForm ι) (τ b1 : ℝ) : ℝ := W.N * log b1 + b1 * τ + log 2 * ∑ y ∈ W.A, down W y - ∑ i, W.w i * logGap (b1 * W.e i)

/-- **Theorem 6** of logistic_peaks.rst (large `b`). Let `τ < 0` be the highest of `T` at the ages (or a number above), and `b1 ≥ N / |τ|`, `b1 > 0`. For `b ≥ b1` and every `a` the log-likelihood is at most `largeBound`. -/
theorem logisticPeaks_large {W : WholeForm ι} (hF : W.Fair) (hA : W.A.Nonempty) {τ b b1 : ℝ} (hτ : ∀ y ∈ W.A, drop W y ≤ τ) (hneg : τ < 0) (h0 : 0 < b1) (h1 : W.N / |τ| ≤ b1) (hb : b1 ≤ b) (a : ℝ) : W.val b a ≤ largeBound W τ b1 := by
  have hb0 : 0 < b := h0.trans_le hb
  set u := a / b with hu
  have ha : a = b * u := by rw [hu]; field_simp
  have i1 : ∑ i, W.m i * logGap (b * W.d i) ≤ 0 := Finset.sum_nonpos fun i _ => mul_nonpos_of_nonneg_of_nonpos (hF.m i) (logGap_neg (mul_pos hb0 (hF.d i)))
  have i2 : ∑ i, W.w i * logGap (b1 * W.e i) ≤ ∑ i, W.w i * logGap (b * W.e i) := Finset.sum_le_sum fun i _ =>
    mul_le_mul_of_nonneg_left (logGap_mono (mul_pos h0 (hF.e i)) (mul_le_mul_of_nonneg_right hb (hF.e i).le)) (hF.w i)
  have i3 : -∑ y ∈ W.A, W.c y * soft (a - b * y) ≤ -(b * ∑ y ∈ W.A, W.c y * max (u - y) 0) + log 2 * ∑ y ∈ W.A, down W y := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_neg_distrib, ← Finset.sum_neg_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun y _ => ?_
    have e : max (a - b * y) 0 = b * max (u - y) 0 := by
      rw [ha, ← mul_sub, mul_max_of_nonneg _ _ hb0.le, mul_zero]
    obtain ⟨s1, s2⟩ := soft_bounds (a - b * y)
    rw [e] at s1 s2
    have k1 := mul_le_mul_of_nonneg_left s1 (up_nonneg W y)
    have k2 := mul_le_mul_of_nonneg_left s2 (down_nonneg W y)
    rw [up_sub_down W y]
    linarith
  have i4 := mul_le_mul_of_nonneg_left (drop_le hF hA hτ u) hb0.le
  -- `N log b + b τ` falls
  have i5 : W.N * log b + b * τ ≤ W.N * log b1 + b1 * τ := by
    have k1 := log_le_sub_one_of_pos (div_pos hb0 h0)
    rw [log_div hb0.ne' h0.ne'] at k1
    have k2 := mul_le_mul_of_nonneg_left k1 hF.N
    rw [abs_of_neg hneg, div_le_iff₀ (by linarith)] at h1
    have k3 : W.N * (b / b1 - 1) ≤ (b - b1) * -τ := by
      have e : W.N * (b / b1 - 1) = (b - b1) * (W.N / b1) := by field_simp
      rw [e]
      refine mul_le_mul_of_nonneg_left ?_ (by linarith)
      rw [div_le_iff₀ h0]; linarith
    linarith
  unfold WholeForm.val largeBound
  unfold drop at i4
  have e : W.V * a - b * W.V1 - b * ∑ y ∈ W.A, W.c y * max (u - y) 0 = b * (W.V * u - W.V1 - ∑ y ∈ W.A, W.c y * max (u - y) 0) := by rw [ha]; ring
  linarith

end Surpyval.LogisticPeaksEdges

#print axioms Surpyval.LogisticPeaksEdges.logisticPeaks_small
#print axioms Surpyval.LogisticPeaksEdges.logisticPeaks_large
