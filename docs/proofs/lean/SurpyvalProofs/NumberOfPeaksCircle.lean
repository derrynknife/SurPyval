import SurpyvalProofs.Ridge

/-!
# A model with infinitely many peaks

Theorem 4 of `docs/proofs/number_of_peaks.rst`. Three states lead round in a circle, 0 to 1 to 2 to 0, at the constant intensities `a, b, c > 0`. Three units are seen at the times 0 and 1 only, the first in state 0 both times, the second in 1 and the third in 2. The likelihood has a strict peak at
`a = b = c = s_j`, `s_j = 4 π j / √3 - 2 π / (3 √3)`, for *every* whole `j ≥ 1` (the page says: from some `j` on).

The proof is another one than that of the page and needs no limit: the mean of the three chances is a third of the trace of `e^Q`, `(1 + 2 e^(-σ/2) cos ω) / 3` with `σ = a + b + c` and `ω² = ab + bc + ca - σ² / 4`, and the mean of their logs is no higher than the log of their mean. For a given `σ`, `ω` is
the largest where the three are equal, and next to `s_j` the cosine rises with `ω`.
-/

set_option linter.unusedSimpArgs false

open Real Set Filter Topology Matrix

namespace Surpyval.NumberOfPeaksCircle

/-- The intensities `Q` of three states in a circle. -/
def circle (a b c : ℝ) : Matrix (Fin 3) (Fin 3) ℝ := !![-a, a, 0; 0, -b, b; c, 0, -c]

/-- The chance to be in the state `i` at the time 1 for a unit in it at the time 0, the entry `(i, i)` of `e^Q`. -/
noncomputable def stay (a b c : ℝ) (i : Fin 3) : ℝ := NormedSpace.exp (circle a b c) i i

/-- The log-likelihood of the three units. -/
noncomputable def circleLik (q : ℝ × ℝ × ℝ) : ℝ := log (stay q.1 q.2.1 q.2.2 0) + log (stay q.1 q.2.1 q.2.2 1) + log (stay q.1 q.2.1 q.2.2 2)

section Exponential

attribute [local instance] Matrix.linftyOpNormedAddCommGroup Matrix.linftyOpNormedRing Matrix.linftyOpNormedAlgebra

/-- A curve of matrices with `M(0) = 1` and `M' = Q M` is `e^(t Q)`. -/
lemma exp_unique {Q : Matrix (Fin 3) (Fin 3) ℝ} {M : ℝ → Matrix (Fin 3) (Fin 3) ℝ} (h0 : M 0 = 1) (h : ∀ t, HasDerivAt M (Q * M t) t) : NormedSpace.exp Q = M 1 := by
  have hd : ∀ t, HasDerivAt (fun t : ℝ => NormedSpace.exp (t • (-Q)) * M t) 0 t := fun t => by
    have h1 := (hasDerivAt_exp_smul_const (𝕂 := ℝ) (-Q) t).mul (h t)
    refine h1.congr_deriv ?_
    rw [mul_assoc, neg_mul, mul_neg, neg_add_cancel]
  have hc := is_const_of_deriv_eq_zero (fun t => (hd t).differentiableAt) (fun t => (hd t).deriv) 1 0
  simp only [one_smul, zero_smul, NormedSpace.exp_zero, h0, mul_one] at hc
  have h2 : NormedSpace.exp Q * NormedSpace.exp (-Q) = 1 := by
    have h3 := Matrix.exp_add_of_commute Q (-Q) (Commute.neg_right (Commute.refl Q))
    rw [add_neg_cancel, NormedSpace.exp_zero] at h3
    exact h3.symm
  calc NormedSpace.exp Q = NormedSpace.exp Q * (NormedSpace.exp (-Q) * M 1) := by rw [hc, mul_one]
    _ = M 1 := by rw [← mul_assoc, h2, one_mul]

/-- `C(t) = e^(-σ t / 2) cos ω t` and `S(t) = e^(-σ t / 2) sin ω t / ω`. -/
noncomputable def wave (σ ω t : ℝ) : ℝ := exp (-(σ / 2) * t) * cos (ω * t)
noncomputable def wave' (σ ω t : ℝ) : ℝ := exp (-(σ / 2) * t) * (sin (ω * t) / ω)

lemma hasDeriv_wave (σ : ℝ) {ω : ℝ} (hω : ω ≠ 0) (t : ℝ) : HasDerivAt (wave σ ω) (-(σ / 2) * wave σ ω t - ω ^ 2 * wave' σ ω t) t ∧ HasDerivAt (wave' σ ω) (-(σ / 2) * wave' σ ω t + wave σ ω t) t := by
  have he : HasDerivAt (fun t : ℝ => exp (-(σ / 2) * t)) (exp (-(σ / 2) * t) * -(σ / 2)) t := by simpa using ((hasDerivAt_id t).const_mul (-(σ / 2))).exp
  have hl : HasDerivAt (fun t : ℝ => ω * t) ω t := by simpa using (hasDerivAt_id t).const_mul ω
  constructor
  · refine (he.mul hl.cos).congr_deriv ?_
    unfold wave wave'; field_simp; ring
  · refine (he.mul (hl.sin.div_const ω)).congr_deriv ?_
    unfold wave wave'; field_simp

/-- `Q³ = -σ Q² - e Q`, with `σ` the sum of the three and `e` that of their products by two. -/
lemma circle_cube (a b c : ℝ) : circle a b c * (circle a b c * circle a b c) = -(a + b + c) • (circle a b c * circle a b c) - (a * b + b * c + c * a) • circle a b c := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [circle, Matrix.mul_apply, Fin.sum_univ_three] <;> ring

/-- **The chances, in a formula**: `e^Q = 1 + u Q + w Q²`. -/
lemma exp_circle {a b c ω : ℝ} (hω : ω ≠ 0) (he : 0 < a * b + b * c + c * a) (h : ω ^ 2 = a * b + b * c + c * a - (a + b + c) ^ 2 / 4) :
    ∃ u w : ℝ, NormedSpace.exp (circle a b c) = 1 + u • circle a b c + w • (circle a b c * circle a b c) ∧
      3 - (a + b + c) * u + (a ^ 2 + b ^ 2 + c ^ 2) * w = 1 + 2 * (exp (-((a + b + c) / 2)) * cos ω) := by
  set σ := a + b + c with hσ
  set e := a * b + b * c + c * a with hedef
  set Q := circle a b c with hQ
  set u : ℝ → ℝ := fun t => σ / e * (1 - wave σ ω t) + (1 - σ ^ 2 / (2 * e)) * wave' σ ω t with hu
  set w : ℝ → ℝ := fun t => 1 / e * (1 - wave σ ω t) - σ / (2 * e) * wave' σ ω t with hw
  have hdu : ∀ t, HasDerivAt u (1 - e * w t) t := fun t => by
    obtain ⟨h1, h2⟩ := hasDeriv_wave σ hω t
    refine (((h1.const_sub 1).const_mul (σ / e)).add (h2.const_mul (1 - σ ^ 2 / (2 * e)))).congr_deriv ?_
    simp only [hw]; rw [h]; field_simp; ring
  have hdw : ∀ t, HasDerivAt w (u t - σ * w t) t := fun t => by
    obtain ⟨h1, h2⟩ := hasDeriv_wave σ hω t
    refine (((h1.const_sub 1).const_mul (1 / e)).sub (h2.const_mul (σ / (2 * e)))).congr_deriv ?_
    simp only [hw, hu]; rw [h]; field_simp; ring
  have w0 : wave σ ω 0 = 1 := by simp [wave]
  have w0' : wave' σ ω 0 = 0 := by simp [wave']
  refine ⟨u 1, w 1, ?_, ?_⟩
  · refine exp_unique (M := fun t => 1 + u t • Q + w t • (Q * Q)) ?_ fun t => ?_
    · simp [hu, hw, w0, w0']
    · refine ((((hdu t).smul_const Q).const_add 1).add ((hdw t).smul_const (Q * Q))).congr_deriv ?_
      rw [mul_add, mul_add, mul_one, mul_smul_comm, mul_smul_comm, circle_cube]
      simp only [← hσ, ← hedef, ← hQ, smul_sub, smul_smul, sub_smul, one_smul, neg_smul, smul_neg, mul_comm (w t)]
      abel
  · have e1 : a ^ 2 + b ^ 2 + c ^ 2 = σ ^ 2 - 2 * e := by rw [hσ, hedef]; ring
    rw [e1]
    have e2 : wave σ ω 1 = exp (-(σ / 2)) * cos ω := by simp [wave]
    rw [← e2]
    simp only [hu, hw]; field_simp; ring

/-- The chances are continuous in the intensities. -/
lemma continuous_stay (i : Fin 3) : Continuous fun q : ℝ × ℝ × ℝ => stay q.1 q.2.1 q.2.2 i := by
  have h1 : Continuous fun q : ℝ × ℝ × ℝ => circle q.1 q.2.1 q.2.2 := by
    refine continuous_matrix fun i j => ?_
    fin_cases i <;> fin_cases j <;> simp [circle] <;> fun_prop
  have h2 : Continuous fun M : Matrix (Fin 3) (Fin 3) ℝ => NormedSpace.exp M := NormedSpace.exp_continuous
  exact (h2.comp h1).matrix_elem i i

end Exponential

/-- **The sum of the three chances**, the trace of `e^Q`. -/
lemma sum_stay {a b c ω : ℝ} (hω : ω ≠ 0) (he : 0 < a * b + b * c + c * a) (h : ω ^ 2 = a * b + b * c + c * a - (a + b + c) ^ 2 / 4) :
    stay a b c 0 + stay a b c 1 + stay a b c 2 = 1 + 2 * (exp (-((a + b + c) / 2)) * cos ω) := by
  obtain ⟨u, w, h1, h2⟩ := exp_circle hω he h
  unfold stay
  rw [h1, ← h2]
  simp [circle, Matrix.mul_apply, Fin.sum_univ_three]
  ring

/-- With equal intensities the three are the same. -/
lemma stay_equal {s : ℝ} (hs : 0 < s) (i : Fin 3) : stay s s s i = (1 + 2 * (exp (-(3 * s / 2)) * cos (√3 / 2 * s))) / 3 := by
  have h3 : √3 ^ 2 = 3 := sq_sqrt (by norm_num)
  have hω : √3 / 2 * s ≠ 0 := by positivity
  have hω2 : (√3 / 2 * s) ^ 2 = s * s + s * s + s * s - (s + s + s) ^ 2 / 4 := by rw [mul_pow, div_pow, h3]; ring
  obtain ⟨u, w, h1, h2⟩ := exp_circle hω (by positivity) hω2
  have e : stay s s s i = 1 - s * u + s ^ 2 * w := by
    unfold stay; rw [h1]
    fin_cases i <;> simp [circle, Matrix.mul_apply, Fin.sum_univ_three] <;> ring
  rw [e, show (3 * s / 2) = (s + s + s) / 2 by ring, ← h2]; ring

/-! ## The two one-dimensional facts -/

/-- `e^(-√3 x) cos x` is, within `π` of `θ_j = 2 π j - π / 3`, the highest at `θ_j` and nowhere else. -/
lemma wave_top (j : ℕ) {x : ℝ} (h1 : 2 * π * j - π / 3 - π < x) (h2 : x < 2 * π * j - π / 3 + π) (hne : x ≠ 2 * π * j - π / 3) :
    exp (-(√3 * x)) * cos x < exp (-(√3 * (2 * π * j - π / 3))) * cos (2 * π * j - π / 3) := by
  set θ := 2 * π * (j : ℝ) - π / 3 with hθ
  have hpi := pi_pos
  have hd : ∀ x, HasDerivAt (fun x => exp (-(√3 * x)) * cos x) (-(2 * exp (-(√3 * x)) * sin (x + π / 3))) x := fun x => by
    have he : HasDerivAt (fun x : ℝ => exp (-(√3 * x))) (exp (-(√3 * x)) * -√3) x := by simpa using ((hasDerivAt_id x).const_mul √3).neg.exp
    refine (he.mul (hasDerivAt_cos x)).congr_deriv ?_
    rw [sin_add, sin_pi_div_three, cos_pi_div_three]; ring
  have hs : ∀ y, sin (y + π / 3) = sin (y - θ) := fun y => by
    have : y + π / 3 = (y - θ) + (j : ℕ) * (2 * π) := by rw [hθ]; ring
    rw [this, sin_add_nat_mul_two_pi]
  have hc : ContinuousOn (fun x => exp (-(√3 * x)) * cos x) univ := fun x _ => (hd x).continuousAt.continuousWithinAt
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · have hm : StrictMonoOn (fun x => exp (-(√3 * x)) * cos x) (Icc (θ - π) θ) := by
      refine strictMonoOn_of_deriv_pos (convex_Icc _ _) (hc.mono (subset_univ _)) fun y hy => ?_
      rw [interior_Icc] at hy
      rw [(hd y).deriv, hs]
      have : sin (y - θ) < 0 := sin_neg_of_neg_of_neg_pi_lt (by linarith [hy.2]) (by linarith [hy.1])
      have := exp_pos (-(√3 * y))
      nlinarith
    exact hm ⟨by linarith, hlt.le⟩ ⟨by linarith, le_rfl⟩ hlt
  · have hm : StrictAntiOn (fun x => exp (-(√3 * x)) * cos x) (Icc θ (θ + π)) := by
      refine strictAntiOn_of_deriv_neg (convex_Icc _ _) (hc.mono (subset_univ _)) fun y hy => ?_
      rw [interior_Icc] at hy
      rw [(hd y).deriv, hs]
      have : 0 < sin (y - θ) := sin_pos_of_pos_of_lt_pi (by linarith [hy.1]) (by linarith [hy.2])
      have := exp_pos (-(√3 * y))
      nlinarith
    exact hm ⟨le_rfl, by linarith⟩ ⟨hgt.le, by linarith⟩ hgt

/-- The cosine rises on the half turn before `2 π j`. -/
lemma cos_rises (j : ℕ) {x y : ℝ} (h1 : 2 * π * j - π ≤ x) (hxy : x < y) (h2 : y ≤ 2 * π * j) : cos x < cos y := by
  have e : ∀ x, cos x = cos (2 * π * j - x) := fun x => by
    have : 2 * π * (j : ℝ) - x = -x + (j : ℕ) * (2 * π) := by ring
    rw [this, cos_add_nat_mul_two_pi, cos_neg]
  rw [e x, e y]
  exact cos_lt_cos_of_nonneg_of_le_pi (by linarith) (by linarith) (by linarith)

/-- The mean of the logs of three numbers is no higher than the log of their mean. -/
lemma three_logs {x y z m : ℝ} (hx : 0 < x) (hy : 0 < y) (hz : 0 < z) (hm : 0 < m) (h : x + y + z ≤ 3 * m) : log x + log y + log z ≤ 3 * log m := by
  have key : ∀ t, 0 < t → log t ≤ log m + (t / m - 1) := fun t ht => by
    have := log_le_sub_one_of_pos (div_pos ht hm)
    rw [log_div ht.ne' hm.ne'] at this; linarith
  have e : x / m + y / m + z / m ≤ 3 := by rw [← add_div, ← add_div, div_le_iff₀ hm]; exact h
  linarith [key x hx, key y hy, key z hz]

/-- And it is lower if the mean is. -/
lemma three_logs_lt {x y z m : ℝ} (hx : 0 < x) (hy : 0 < y) (hz : 0 < z) (hm : 0 < m) (h : x + y + z < 3 * m) : log x + log y + log z < 3 * log m := by
  have key : ∀ t, 0 < t → log t ≤ log m + (t / m - 1) := fun t ht => by
    have := log_le_sub_one_of_pos (div_pos ht hm)
    rw [log_div ht.ne' hm.ne'] at this; linarith
  have e : x / m + y / m + z / m < 3 := by rw [← add_div, ← add_div, div_lt_iff₀ hm]; exact h
  linarith [key x hx, key y hy, key z hz]

/-- `s_j = 4 π j / √3 - 2 π / (3 √3)`. -/
noncomputable def peakAt (j : ℕ) : ℝ := 4 * π * j / √3 - 2 * π / (3 * √3)

lemma peakAt_turn (j : ℕ) : √3 / 2 * peakAt j = 2 * π * j - π / 3 := by
  unfold peakAt; have : √3 ≠ 0 := by positivity
  field_simp; ring

lemma peakAt_pos {j : ℕ} (hj : 1 ≤ j) : 0 < peakAt j := by
  have h1 := peakAt_turn j
  have hj' : (1 : ℝ) ≤ j := by exact_mod_cast hj
  have h2 : 0 < √3 / 2 * peakAt j := by rw [h1]; nlinarith [pi_pos]
  exact (pos_iff_pos_of_mul_pos h2).mp (by positivity)

/-- The mean of the three chances at `s_j`. -/
noncomputable def topMean (j : ℕ) : ℝ := (1 + 2 * (exp (-(√3 * (2 * π * j - π / 3))) * cos (2 * π * j - π / 3))) / 3

lemma cos_turn (j : ℕ) : cos (2 * π * j - π / 3) = 1 / 2 := by
  have : 2 * π * (j : ℝ) - π / 3 = -(π / 3) + (j : ℕ) * (2 * π) := by ring
  rw [this, cos_add_nat_mul_two_pi, cos_neg, cos_pi_div_three]

lemma topMean_pos (j : ℕ) : 0 < topMean j := by unfold topMean; rw [cos_turn]; positivity

lemma sq_root3 : √3 ^ 2 = 3 := sq_sqrt (by norm_num)

lemma stay_peakAt {j : ℕ} (hj : 1 ≤ j) (i : Fin 3) : stay (peakAt j) (peakAt j) (peakAt j) i = topMean j := by
  have ht := peakAt_turn j
  rw [stay_equal (peakAt_pos hj), topMean, ht]
  have : 3 * peakAt j / 2 = √3 * (2 * π * j - π / 3) := by rw [← ht]; linear_combination (-(peakAt j / 2)) * sq_root3
  rw [this]

/-- **Near `s_j` the sum of the three chances is lower than at it**, for intensities that are not all `s_j`. -/
lemma sum_below {j : ℕ} (hj : 1 ≤ j) {a b c : ℝ} (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) (h1 : √3 / 2 * ((a + b + c) / 3) < 2 * π * j) (h2 : 2 * π * j - π / 3 - π < √3 / 2 * ((a + b + c) / 3))
    (h3 : (2 * π * j - π) ^ 2 < a * b + b * c + c * a - (a + b + c) ^ 2 / 4) (hne : ¬ (a = peakAt j ∧ b = peakAt j ∧ c = peakAt j)) :
    stay a b c 0 + stay a b c 1 + stay a b c 2 < 3 * topMean j := by
  have ht := peakAt_turn j
  have hpi := pi_pos
  have hlow : 0 < 2 * π * (j : ℝ) - π := by
    have : (1 : ℝ) ≤ j := by exact_mod_cast hj
    nlinarith
  obtain ⟨r, hr⟩ : ∃ r, r = a * b + b * c + c * a - (a + b + c) ^ 2 / 4 := ⟨_, rfl⟩
  rw [← hr] at h3
  have hr0 : 0 < r := (pow_pos hlow 2).trans h3
  obtain ⟨ω, hω0, hω2, hωlow⟩ : ∃ ω, 0 < ω ∧ ω ^ 2 = r ∧ 2 * π * j - π < ω := ⟨√r, sqrt_pos.mpr hr0, sq_sqrt hr0.le, lt_sqrt_of_sq_lt h3⟩
  have hsum := sum_stay hω0.ne' (by positivity) (hω2.trans hr)
  obtain ⟨x, hx⟩ : ∃ x, x = √3 / 2 * ((a + b + c) / 3) := ⟨_, rfl⟩
  rw [← hx] at h1 h2
  have hx0 : 0 < x := by rw [hx]; positivity
  have hx2 : x ^ 2 = ω ^ 2 + ((a - b) ^ 2 + (b - c) ^ 2 + (c - a) ^ 2) / 6 := by
    rw [hω2, hr, hx, mul_pow, div_pow, sq_root3]; ring
  have hωx : ω ≤ x := by
    refine le_of_sq_le_sq ?_ hx0.le
    rw [hx2]; nlinarith [sq_nonneg (a - b), sq_nonneg (b - c), sq_nonneg (c - a)]
  have hE : -((a + b + c) / 2) = -(√3 * x) := by rw [hx]; linear_combination ((a + b + c) / 6) * sq_root3
  rw [hE] at hsum
  have hexp := exp_pos (-(√3 * x))
  have hle : cos ω ≤ cos x := by
    rcases eq_or_lt_of_le hωx with e | e
    · rw [e]
    · exact (cos_rises j hωlow.le e h1.le).le
  rw [hsum]
  unfold topMean
  by_cases hxθ : x = 2 * π * j - π / 3
  · -- the same sum, and not all equal: the turn is shorter
    have hlt : ω < x := by
      refine lt_of_le_of_ne hωx fun e => hne ?_
      rw [e] at hx2
      have h0 : (a - b) ^ 2 + (b - c) ^ 2 + (c - a) ^ 2 = 0 := by linarith
      have hab : a - b = 0 := by nlinarith [sq_nonneg (a - b), sq_nonneg (b - c), sq_nonneg (c - a)]
      have hbc : b - c = 0 := by nlinarith [sq_nonneg (a - b), sq_nonneg (b - c), sq_nonneg (c - a)]
      have h5 : √3 / 2 * a = √3 / 2 * peakAt j := by rw [ht, ← hxθ, hx]; linear_combination (√3 / 2) * (2 / 3 * hab + 1 / 3 * hbc)
      have h6 : a = peakAt j := mul_left_cancel₀ (by positivity) h5
      exact ⟨h6, by linarith, by linarith⟩
    have h4 := cos_rises j hωlow.le hlt h1.le
    have h5 := mul_lt_mul_of_pos_left h4 hexp
    rw [hxθ] at h5 ⊢; linarith
  · have h4 := wave_top j h2 (by linarith) hxθ
    have h5 := mul_le_mul_of_nonneg_left hle hexp.le
    linarith

/-- **Theorem 4** of number_of_peaks.rst. At `a = b = c = s_j` the likelihood of the three units has a strict peak among all intensities above 0, for every whole `j ≥ 1`. -/
theorem numberOfPeaks_circle {j : ℕ} (hj : 1 ≤ j) : IsPeakOf circleLik (Ioi 0 ×ˢ Ioi 0 ×ˢ Ioi 0) (peakAt j, peakAt j, peakAt j) := by
  have hs0 : 0 < peakAt j := peakAt_pos hj
  have ht := peakAt_turn j
  have hpi := pi_pos
  have hsm := stay_peakAt hj
  have hm0 := topMean_pos j
  refine ⟨⟨hs0, hs0, hs0⟩, ?_⟩
  -- near it the chances are above 0, and the turn is between half a turn before `2 π j` and `2 π j`
  have pos : ∀ i, ∀ᶠ q : ℝ × ℝ × ℝ in 𝓝 (peakAt j, peakAt j, peakAt j), 0 < stay q.1 q.2.1 q.2.2 i := fun i =>
    (continuous_stay i).continuousAt.eventually (lt_mem_nhds (by change 0 < stay _ _ _ i; rw [hsm]; exact hm0))
  have hlow : 0 < 2 * π * (j : ℝ) - π := by
    have : (1 : ℝ) ≤ j := by exact_mod_cast hj
    nlinarith
  have c1 : ∀ᶠ q : ℝ × ℝ × ℝ in 𝓝 (peakAt j, peakAt j, peakAt j), √3 / 2 * ((q.1 + q.2.1 + q.2.2) / 3) < 2 * π * j ∧ 2 * π * j - π / 3 - π < √3 / 2 * ((q.1 + q.2.1 + q.2.2) / 3) := by
    have hc : Continuous fun q : ℝ × ℝ × ℝ => √3 / 2 * ((q.1 + q.2.1 + q.2.2) / 3) := by fun_prop
    have h0 : √3 / 2 * ((peakAt j + peakAt j + peakAt j) / 3) = 2 * π * j - π / 3 := by rw [← ht]; ring
    exact (hc.continuousAt.eventually (gt_mem_nhds (by change √3 / 2 * ((peakAt j + peakAt j + peakAt j) / 3) < _; rw [h0]; linarith))).and
      (hc.continuousAt.eventually (lt_mem_nhds (by change _ < √3 / 2 * ((peakAt j + peakAt j + peakAt j) / 3); rw [h0]; linarith)))
  have c2 : ∀ᶠ q : ℝ × ℝ × ℝ in 𝓝 (peakAt j, peakAt j, peakAt j), (2 * π * j - π) ^ 2 < q.1 * q.2.1 + q.2.1 * q.2.2 + q.2.2 * q.1 - (q.1 + q.2.1 + q.2.2) ^ 2 / 4 := by
    have hc : Continuous fun q : ℝ × ℝ × ℝ => q.1 * q.2.1 + q.2.1 * q.2.2 + q.2.2 * q.1 - (q.1 + q.2.1 + q.2.2) ^ 2 / 4 := by fun_prop
    refine hc.continuousAt.eventually (lt_mem_nhds ?_)
    change _ < peakAt j * peakAt j + peakAt j * peakAt j + peakAt j * peakAt j - (peakAt j + peakAt j + peakAt j) ^ 2 / 4
    have : peakAt j * peakAt j + peakAt j * peakAt j + peakAt j * peakAt j - (peakAt j + peakAt j + peakAt j) ^ 2 / 4 = (2 * π * j - π / 3) ^ 2 := by rw [← ht, mul_pow, div_pow, sq_root3]; ring
    rw [this]
    exact pow_lt_pow_left₀ (by linarith) hlow.le two_ne_zero
  filter_upwards [pos 0, pos 1, pos 2, c1, c2] with q p0 p1 p2 hc1 hc2 hq hne
  have v0 : circleLik (peakAt j, peakAt j, peakAt j) = 3 * log (topMean j) := by unfold circleLik; rw [hsm, hsm, hsm]; ring
  rw [v0]
  refine three_logs_lt p0 p1 p2 hm0 (sum_below hj hq.1 hq.2.1 hq.2.2 hc1.1 hc1.2 hc2 fun h => hne ?_)
  exact Prod.ext h.1 (Prod.ext h.2.1 h.2.2)

/-- **So the likelihood has infinitely many strict peaks.** -/
theorem numberOfPeaks_infinite : {q | IsPeakOf circleLik (Ioi 0 ×ˢ Ioi 0 ×ˢ Ioi 0) q}.Infinite := by
  have inj : Function.Injective fun j : ℕ => (peakAt (j + 1), peakAt (j + 1), peakAt (j + 1)) := by
    intro i j h
    have h1 : peakAt (i + 1) = peakAt (j + 1) := congrArg Prod.fst h
    have h2 := peakAt_turn (i + 1)
    rw [h1, peakAt_turn] at h2
    have h3 : 2 * π * (((j + 1 : ℕ) : ℝ) - ((i + 1 : ℕ) : ℝ)) = 0 := by linarith
    have h4 := (mul_eq_zero.mp h3).resolve_left (by positivity)
    push_cast at h4
    have : (j : ℝ) = i := by linarith
    exact_mod_cast this.symm
  refine (infinite_range_of_injective inj).mono ?_
  rintro _ ⟨j, rfl⟩
  exact numberOfPeaks_circle (by omega)

end Surpyval.NumberOfPeaksCircle

#print axioms Surpyval.NumberOfPeaksCircle.numberOfPeaks_circle
#print axioms Surpyval.NumberOfPeaksCircle.numberOfPeaks_infinite
