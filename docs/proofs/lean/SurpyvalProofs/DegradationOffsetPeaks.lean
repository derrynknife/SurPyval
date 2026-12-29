import SurpyvalProofs.DegradationOffset

/-!
# Offset exponential paths of a unit: how many peaks

Theorem 15 of `degradation_joint.rst`: at `m` different times the fit of `a + b exp (c x)`, `c ≠ 0`, has at most
`(m² (m + 1) + 2 m - 2) / 4` peaks.
-/

open Filter Topology Set Real

namespace Surpyval.DegradationOffsetPeaks

open Surpyval.DegradationExpPaths Surpyval.DegradationCurvedPaths Surpyval.DegradationCurvedPeaks Surpyval.DegradationOffset

variable {ι : Type*} [Fintype ι] {x y : ι → ℝ}

/-- Between two local maxima the slope is 0 somewhere; the function need only have one between the two. -/
lemma valley_on {f f' : ℝ → ℝ} {x y : ℝ} (hxy : x < y) (hf : ∀ z ∈ Icc x y, HasDerivAt f (f' z) z)
    (hx : IsLocalMax f x) (hy : IsLocalMax f y) : ∃ z ∈ Ioo x y, f' z = 0 := by
  by_contra h
  push Not at h
  have hc : ContinuousOn f (Icc x y) := fun z hz => (hf z hz).continuousAt.continuousWithinAt
  obtain ⟨m, hm, hmin⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr hxy.le) hc
  have flat : ∀ (p : ℝ) (l : Filter ℝ) [l.NeBot], l ≤ 𝓝 p → l ≤ 𝓟 (Ioo x y) → IsLocalMax f p → f p ≤ f m → False := by
    intro p l _ hl hl' hp hpm
    have h1 : ∀ᶠ z in l, f z ≤ f p := hl hp
    have h2 : ∀ᶠ z in l, z ∈ Ioo x y := hl' (mem_principal_self _)
    obtain ⟨z, hz1, hz2⟩ := (h1.and h2).exists
    have : f z = f m := le_antisymm (hz1.trans hpm) (hmin (Ioo_subset_Icc_self hz2))
    have hzmin : IsLocalMin f z := by
      filter_upwards [Ioo_mem_nhds hz2.1 hz2.2] with w hw
      rw [this]; exact hmin (Ioo_subset_Icc_self hw)
    exact h z hz2 (hzmin.hasDerivAt_eq_zero (hf z (Ioo_subset_Icc_self hz2)))
  rcases eq_or_lt_of_le hm.1 with rfl | h1
  · exact flat x (𝓝[>] x) nhdsWithin_le_nhds (le_principal_iff.mpr (Ioo_mem_nhdsGT hxy)) hx le_rfl
  rcases eq_or_lt_of_le hm.2 with rfl | h2
  · exact flat m (𝓝[<] m) nhdsWithin_le_nhds (le_principal_iff.mpr (Ioo_mem_nhdsLT hxy)) hy le_rfl
  have hmm : IsLocalMin f m := by
    filter_upwards [Ioo_mem_nhds h1 h2] with w hw
    exact hmin (Ioo_subset_Icc_self hw)
  exact h m ⟨h1, h2⟩ (hmm.hasDerivAt_eq_zero (hf m hm))

/-! ## The sums of exponentials -/

/-- The product of `y` about its mean and the path. -/
noncomputable def offP (x y : ι → ℝ) (c : ℝ) : ℝ := ∑ i, aboutMean y i * exp (x i * c)

open Classical in
/-- What the pair `(i, j)` counts in the squares about the mean. -/
noncomputable def pairW (p : ι × ι) : ℝ := (if p.1 = p.2 then 1 else 0) - 1 / Fintype.card ι

/-- The squares of the path about its mean. -/
noncomputable def offR (x : ι → ℝ) (c : ℝ) : ℝ := ∑ p : ι × ι, pairW p * exp ((x p.1 + x p.2) * c)

/-- `2 P' R - P R'`, as one sum. -/
noncomputable def offH (x y : ι → ℝ) (c : ℝ) : ℝ := ∑ k : ι × (ι × ι),
  aboutMean y k.1 * pairW k.2 * (2 * x k.1 - (x k.2.1 + x k.2.2)) * exp ((x k.1 + (x k.2.1 + x k.2.2)) * c)

lemma offP_eq [Nonempty ι] (c : ℝ) : ∑ i, aboutMean y i * aboutMean (fun i => exp (c * x i)) i = offP x y c := by
  have : ∀ i, aboutMean y i * aboutMean (fun i => exp (c * x i)) i
      = aboutMean y i * exp (x i * c) - meanOf (fun i => exp (c * x i)) * aboutMean y i := fun i => by
    rw [mul_comm (x i)]; simp only [aboutMean]; ring
  rw [Finset.sum_congr rfl fun i _ => this i, Finset.sum_sub_distrib, ← Finset.mul_sum, about_sum, mul_zero, sub_zero]
  rfl

lemma offR_eq [Nonempty ι] (c : ℝ) : ∑ i, aboutMean (fun i => exp (c * x i)) i ^ 2 = offR x c := by
  classical
  have hN : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have h1 : ∑ i, aboutMean (fun i => exp (c * x i)) i ^ 2
      = (∑ i, exp (c * x i) ^ 2) - (∑ i, exp (c * x i)) ^ 2 / Fintype.card ι := by
    have : ∀ i, aboutMean (fun i => exp (c * x i)) i ^ 2 = exp (c * x i) ^ 2
        - 2 * meanOf (fun i => exp (c * x i)) * exp (c * x i) + meanOf (fun i => exp (c * x i)) ^ 2 := fun i => by
      simp only [aboutMean]; ring
    rw [Finset.sum_congr rfl fun i _ => this i, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
      Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    unfold meanOf; field_simp; ring
  have h2 : offR x c = (∑ i, ∑ j, (if i = j then 1 else 0) * exp ((x i + x j) * c))
      - ∑ i, ∑ j, 1 / (Fintype.card ι : ℝ) * exp ((x i + x j) * c) := by
    unfold offR pairW
    rw [← Finset.univ_product_univ, Finset.sum_product, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by rw [sub_mul]
  rw [h1, h2]
  congr 1
  · refine Finset.sum_congr rfl fun i _ => ?_
    simp only [ite_mul, one_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
    rw [sq, ← exp_add]; congr 1; ring
  · rw [sq, Finset.sum_mul_sum, Finset.sum_div]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    have : exp ((x i + x j) * c) = exp (c * x i) * exp (c * x j) := by rw [← exp_add]; congr 1; ring
    rw [this]; field_simp

lemma exp_line_slope (r c : ℝ) : HasDerivAt (fun c : ℝ => exp (r * c)) (r * exp (r * c)) c := by
  have := ((hasDerivAt_id' c).const_mul r).exp
  exact this.congr_deriv (by ring)

lemma offG_slope [Nonempty ι] (hd : ∃ i j, x i ≠ x j) {c : ℝ} (hc : c ≠ 0) :
    HasDerivAt (fun c : ℝ => lineG y fun i => exp (c * x i)) (offP x y c * offH x y c / offR x c ^ 2) c := by
  have hR : 0 < offR x c := by rw [← offR_eq]; exact about_pos (exp_differ hc hd)
  have e : (fun c : ℝ => lineG y fun i => exp (c * x i)) = fun c => offP x y c ^ 2 / offR x c := funext fun c => by
    unfold lineG; rw [offP_eq, offR_eq]
  rw [e]
  have h1 : HasDerivAt (offP x y) (∑ i, aboutMean y i * (x i * exp (x i * c))) c := by
    unfold offP; exact HasDerivAt.fun_sum fun i _ => (exp_line_slope (x i) c).const_mul _
  have h2 : HasDerivAt (offR x) (∑ p : ι × ι, pairW p * ((x p.1 + x p.2) * exp ((x p.1 + x p.2) * c))) c := by
    unfold offR; exact HasDerivAt.fun_sum fun p _ => (exp_line_slope (x p.1 + x p.2) c).const_mul _
  refine ((h1.fun_pow 2).fun_div h2 hR.ne').congr_deriv ?_
  have h3 : offH x y c = 2 * ((∑ i, aboutMean y i * (x i * exp (x i * c))) * offR x c)
      - offP x y c * ∑ p : ι × ι, pairW p * ((x p.1 + x p.2) * exp ((x p.1 + x p.2) * c)) := by
    unfold offH offP offR
    rw [Finset.sum_mul_sum, Finset.sum_mul_sum, Finset.mul_sum, ← Finset.univ_product_univ, Finset.sum_product,
      ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun p _ => ?_
    have : exp ((x k + (x p.1 + x p.2)) * c) = exp (x k * c) * exp ((x p.1 + x p.2) * c) := by rw [← exp_add]; congr 1; ring
    rw [this]; ring
  rw [h3]; push_cast; ring

/-! ## Peaks -/

/-- A peak of the fit: a smaller sum of squares than anywhere else near. -/
def IsOffPeak (x y : ι → ℝ) (p : ℝ × ℝ × ℝ) : Prop := ∀ᶠ p' in 𝓝 p, p' ≠ p → offSquares x y p < offSquares x y p'

/-- The best `b` at `c`, -/
noncomputable def bestB (x y : ι → ℝ) (c : ℝ) : ℝ :=
  (∑ i, aboutMean y i * aboutMean (fun i => exp (c * x i)) i) / ∑ i, aboutMean (fun i => exp (c * x i)) i ^ 2

/-- and the best `a`. -/
noncomputable def bestA (x y : ι → ℝ) (c : ℝ) : ℝ := meanOf y - bestB x y c * meanOf fun i => exp (c * x i)

lemma offSquares_eq [Nonempty ι] (hd : ∃ i j, x i ≠ x j) {c : ℝ} (hc : c ≠ 0) (a b : ℝ) :
    offSquares x y (a, b, c) = (∑ i, aboutMean y i ^ 2) - (lineG y fun i => exp (c * x i))
      + (∑ i, aboutMean (fun i => exp (c * x i)) i ^ 2) * (b - bestB x y c) ^ 2
      + Fintype.card ι * (meanOf y - (a + b * meanOf fun i => exp (c * x i))) ^ 2 :=
  line_squares (about_pos (exp_differ hc hd)) a b

lemma off_peak (hd : ∃ i j, x i ≠ x j) {p : ℝ × ℝ × ℝ} (hc : p.2.2 ≠ 0) (hp : IsOffPeak x y p) :
    p = (bestA x y p.2.2, bestB x y p.2.2, p.2.2) ∧
      ∀ᶠ c in 𝓝 p.2.2, c ≠ p.2.2 → (lineG y fun i => exp (c * x i)) < lineG y fun i => exp (p.2.2 * x i) := by
  have : Nonempty ι := ⟨hd.choose⟩
  obtain ⟨a, b, c⟩ := p
  have hc : c ≠ 0 := hc
  have hR := about_pos (exp_differ hc hd)
  have h1 : ((a, b, c) : ℝ × ℝ × ℝ) = (bestA x y c, bestB x y c, c) := by
    by_contra hne
    -- a step towards the best `a` and `b` is as good
    have hcont : ContinuousAt (fun t : ℝ => ((a + t * (bestA x y c - a), b + t * (bestB x y c - b), c) : ℝ × ℝ × ℝ)) 0 := by
      fun_prop
    have h2 : ∀ᶠ p' in 𝓝 ((a + 0 * (bestA x y c - a), b + 0 * (bestB x y c - b), c) : ℝ × ℝ × ℝ),
        p' ≠ (a, b, c) → offSquares x y (a, b, c) < offSquares x y p' := by
      rw [zero_mul, zero_mul, add_zero, add_zero]; exact hp
    obtain ⟨t, h3, ht⟩ := (((hcont.eventually h2).filter_mono nhdsWithin_le_nhds).and
      (Ioo_mem_nhdsGT (zero_lt_one' ℝ))).exists
    have h4 := h3 fun h => hne (by
      simp only [Prod.mk.injEq] at h
      have e1 := (mul_eq_zero.1 (by linarith [h.1] : t * (bestA x y c - a) = 0)).resolve_left ht.1.ne'
      have e2 := (mul_eq_zero.1 (by linarith [h.2.1] : t * (bestB x y c - b) = 0)).resolve_left ht.1.ne'
      rw [sub_eq_zero.1 e1, sub_eq_zero.1 e2])
    rw [offSquares_eq hd hc, offSquares_eq hd hc] at h4
    have e1 : (b + t * (bestB x y c - b) - bestB x y c) ^ 2 = (1 - t) ^ 2 * (b - bestB x y c) ^ 2 := by ring
    have e2 : (meanOf y - (a + t * (bestA x y c - a) + (b + t * (bestB x y c - b)) * meanOf fun i => exp (c * x i))) ^ 2
        = (1 - t) ^ 2 * (meanOf y - (a + b * meanOf fun i => exp (c * x i))) ^ 2 := by unfold bestA; ring
    rw [e1, e2] at h4
    have h5 : (1 - t) ^ 2 ≤ 1 := by nlinarith [ht.1, ht.2]
    have g1 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right h5 (sq_nonneg (b - bestB x y c))) hR.le
    have g2 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right h5
      (sq_nonneg (meanOf y - (a + b * meanOf fun i => exp (c * x i))))) (Nat.cast_nonneg (α := ℝ) (Fintype.card ι))
    linarith
  refine ⟨h1, ?_⟩
  have low : ∀ c', c' ≠ 0 → offSquares x y (bestA x y c', bestB x y c', c')
      = (∑ i, aboutMean y i ^ 2) - lineG y fun i => exp (c' * x i) := fun c' hc' => by
    rw [offSquares_eq hd hc']; unfold bestA; ring
  have hv : ∀ i, ContinuousAt (fun c : ℝ => exp (c * x i)) c := fun i => by fun_prop
  have hmean : ContinuousAt (fun c : ℝ => meanOf fun i => exp (c * x i)) c := by
    unfold meanOf; exact (tendsto_finsetSum _ fun i _ => hv i).div_const _
  have hab : ∀ i, ContinuousAt (fun c : ℝ => aboutMean (fun i => exp (c * x i)) i) c := fun i => (hv i).sub hmean
  have hB : ContinuousAt (bestB x y) c := ContinuousAt.div (tendsto_finsetSum _ fun i _ => (hab i).const_mul _)
    (tendsto_finsetSum _ fun i _ => (hab i).pow 2) hR.ne'
  have hA : ContinuousAt (bestA x y) c := continuousAt_const.sub (hB.mul hmean)
  have hcont : ContinuousAt (fun c => ((bestA x y c, bestB x y c, c) : ℝ × ℝ × ℝ)) c := hA.prodMk (hB.prodMk continuousAt_id)
  have h2 : ∀ᶠ p' in 𝓝 ((bestA x y c, bestB x y c, c) : ℝ × ℝ × ℝ), p' ≠ (a, b, c) →
      offSquares x y (a, b, c) < offSquares x y p' := by rw [← h1]; exact hp
  filter_upwards [hcont.eventually h2, isOpen_ne.mem_nhds hc] with c' h3 hc' hne
  have h4 := h3 fun h => hne (congrArg (fun p : ℝ × ℝ × ℝ => p.2.2) h)
  rw [h1, low c hc, low c' hc'] at h4
  show (lineG y fun i => exp (c' * x i)) < lineG y fun i => exp (c * x i)
  linarith

open Classical in
/-- **Theorem 15 (offset exponential, peaks)** of degradation_joint.rst. At `m ≥ 2` different times the fit has at most
`(m² (m + 1) + 2 m - 2) / 4` peaks with `c ≠ 0`. -/
theorem offset_path_peaks (hd : ∃ i j, x i ≠ x j) (S : Finset (ℝ × ℝ × ℝ)) (hS : ∀ p ∈ S, p.2.2 ≠ 0 ∧ IsOffPeak x y p) :
    4 * S.card ≤ times x ^ 2 * (times x + 1) + 2 * times x - 2 := by
  have hι : Nonempty ι := ⟨hd.choose⟩
  have hm := two_times_card hd
  rcases S.eq_empty_or_nonempty with rfl | ⟨p₀, hp₀⟩
  · simp
  set W := Finset.univ.image x with hW
  have hWm : W.card = times x := by unfold times; congr!
  have memW : ∀ i, x i ∈ W := fun i => Finset.mem_image_of_mem _ (Finset.mem_univ _)
  -- the peaks as values of `c`
  let X := S.image fun p => p.2.2
  have hX : X.card = S.card := Finset.card_image_of_injOn fun p hp p' hp' h => by
    have h : p.2.2 = p'.2.2 := h
    rw [(off_peak hd (hS p hp).1 (hS p hp).2).1, (off_peak hd (hS p' hp').1 (hS p' hp').2).1, h]
  have hhigh : ∀ c ∈ X, c ≠ 0 ∧ ∀ᶠ c' in 𝓝 c, c' ≠ c → (lineG y fun i => exp (c' * x i)) < lineG y fun i => exp (c * x i) := by
    intro c hc
    obtain ⟨p, hp, rfl⟩ := Finset.mem_image.1 hc
    exact ⟨(hS p hp).1, (off_peak hd (hS p hp).1 (hS p hp).2).2⟩
  have hloc : ∀ c ∈ X, IsLocalMax (fun c : ℝ => lineG y fun i => exp (c * x i)) c := fun c hc => by
    filter_upwards [(hhigh c hc).2] with c' h
    by_cases he : c' = c
    · rw [he]
    · exact (h he).le
  -- neither sum is 0 throughout, or there would be no peak
  have notflat : ¬∀ c, offP x y c * offH x y c = 0 := by
    intro hz
    obtain ⟨hc0, hev⟩ := hhigh _ (Finset.mem_image_of_mem _ hp₀)
    set c := p₀.2.2
    -- `c'` on the far side of `c` from 0
    obtain ⟨ε, hε, hball⟩ := Metric.eventually_nhds_iff_ball.1 hev
    have hder : ∀ z, z ≠ 0 → HasDerivAt (fun c : ℝ => lineG y fun i => exp (c * x i)) 0 z := fun z h0 =>
      (offG_slope hd h0).congr_deriv (by rw [hz, zero_div])
    rcases lt_or_gt_of_ne hc0 with hneg | hpos
    · have h1 := hball (c - ε / 2) (by rw [Metric.mem_ball, dist_eq]; rw [show c - ε / 2 - c = -(ε / 2) by ring, abs_neg, abs_of_pos (by positivity)]; linarith) (by linarith)
      have h2 := (convex_Iio (0 : ℝ)).is_const_of_fderivWithin_eq_zero (𝕜 := ℝ)
        (f := fun c : ℝ => lineG y fun i => exp (c * x i)) (fun z hz => (hder z (ne_of_lt hz)).differentiableAt.differentiableWithinAt)
        (fun z hz => by
          rw [fderivWithin_of_isOpen isOpen_Iio hz, (hder z (ne_of_lt hz)).hasFDerivAt.fderiv]; ext; simp)
        (show c - ε / 2 ∈ Iio (0 : ℝ) from mem_Iio.2 (by linarith)) (mem_Iio.2 hneg)
      exact absurd h1 (by rw [h2]; exact lt_irrefl _)
    · have h1 := hball (c + ε / 2) (by rw [Metric.mem_ball, dist_eq]; rw [show c + ε / 2 - c = ε / 2 by ring, abs_of_pos (by positivity)]; linarith) (by linarith)
      have h2 := (convex_Ioi (0 : ℝ)).is_const_of_fderivWithin_eq_zero (𝕜 := ℝ)
        (f := fun c : ℝ => lineG y fun i => exp (c * x i)) (fun z hz => (hder z (ne_of_gt hz)).differentiableAt.differentiableWithinAt)
        (fun z hz => by
          rw [fderivWithin_of_isOpen isOpen_Ioi hz, (hder z (ne_of_gt hz)).hasFDerivAt.fderiv]; ext; simp)
        (show c + ε / 2 ∈ Ioi (0 : ℝ) from mem_Ioi.2 (by linarith)) (mem_Ioi.2 hpos)
      exact absurd h1 (by rw [h2]; exact lt_irrefl _)
  push Not at notflat
  obtain ⟨c₁, h1⟩ := notflat
  -- the rates
  let W2 := W.sym2.image (Sym2.lift ⟨fun u v => u + v, fun u v => add_comm u v⟩)
  have hW2 : ∀ i j, x i + x j ∈ W2 := fun i j =>
    Finset.mem_image.2 ⟨s(x i, x j), Finset.mk_mem_sym2_iff.2 ⟨memW i, memW j⟩, rfl⟩
  have hW2c : W2.card ≤ (W.card + 1).choose 2 := Finset.card_image_le.trans (Finset.card_sym2 W).le
  let T := Finset.image₂ (fun u v => u + v) W W2
  have hTc : T.card ≤ W.card * W2.card := Finset.card_image₂_le _ _ _
  have zeroP : ∀ t : Finset ℝ, (∀ c ∈ t, offP x y c = 0) → t.card ≤ W.card - 1 := fun t ht =>
    sum_zeros Finset.univ x (aboutMean y) W (fun i _ => memW i) ⟨c₁, (mul_ne_zero_iff.1 h1).1⟩ t ht
  have zeroH : ∀ t : Finset ℝ, (∀ c ∈ t, offH x y c = 0) → t.card ≤ T.card - 1 := fun t ht =>
    sum_zeros Finset.univ (fun k : ι × (ι × ι) => x k.1 + (x k.2.1 + x k.2.2))
      (fun k => aboutMean y k.1 * pairW k.2 * (2 * x k.1 - (x k.2.1 + x k.2.2))) T
      (fun k _ => Finset.mem_image₂_of_mem (memW _) (hW2 _ _)) ⟨c₁, (mul_ne_zero_iff.1 h1).2⟩ t ht
  let Z : Set ℝ := {c | offP x y c = 0 ∨ offH x y c = 0}
  have hZ : ∀ t : Finset ℝ, (∀ c ∈ t, c ∈ Z) → t.card ≤ (W.card - 1) + (T.card - 1) := by
    intro t ht
    have h2 : t ⊆ (t.filter fun c => offP x y c = 0) ∪ t.filter fun c => offH x y c = 0 := fun c hc => by
      rcases ht c hc with h | h
      · exact Finset.mem_union_left _ (Finset.mem_filter.2 ⟨hc, h⟩)
      · exact Finset.mem_union_right _ (Finset.mem_filter.2 ⟨hc, h⟩)
    refine (Finset.card_le_card h2).trans ((Finset.card_union_le _ _).trans (add_le_add ?_ ?_))
    · exact zeroP _ fun c hc => (Finset.mem_filter.1 hc).2
    · exact zeroH _ fun c hc => (Finset.mem_filter.1 hc).2
  have inZ : ∀ c, c ≠ 0 → offP x y c * offH x y c / offR x c ^ 2 = 0 → c ∈ Z := fun c hc h => by
    have hR : 0 < offR x c := by rw [← offR_eq]; exact about_pos (exp_differ hc hd)
    exact mul_eq_zero.1 ((div_eq_zero_iff.1 h).resolve_right (pow_ne_zero 2 hR.ne'))
  have h0Z : (0 : ℝ) ∈ Z := Or.inl (by simp [offP, about_sum])
  have hcount := peaks_between Z hZ X (fun c hc => inZ c (hhigh c hc).1
    ((hloc c hc).hasDerivAt_eq_zero (offG_slope hd (hhigh c hc).1))) fun c hc c' hc' hlt => by
      by_cases h2 : (0 : ℝ) ∈ Ioo c c'
      · exact ⟨0, h2, h0Z⟩
      · have hne : ∀ z ∈ Icc c c', z ≠ 0 := by
          rintro z hz rfl
          exact h2 ⟨lt_of_le_of_ne hz.1 (hhigh c hc).1, lt_of_le_of_ne hz.2 (hhigh c' hc').1.symm⟩
        obtain ⟨z, hz, h3⟩ := valley_on hlt (fun z hz => offG_slope (y := y) hd (hne z hz)) (hloc c hc) (hloc c' hc')
        exact ⟨z, hz, inZ z (hne z (Ioo_subset_Icc_self hz)) h3⟩
  rw [hX, hWm] at hcount
  rw [hWm] at hW2c hTc
  have h5 : 2 * (times x + 1).choose 2 = times x * (times x + 1) := by
    have := Nat.choose_two_right (times x + 1)
    rw [this, Nat.add_sub_cancel]
    have h6 : 2 ∣ (times x + 1) * times x := by rw [mul_comm]; exact (Nat.even_mul_succ_self (times x)).two_dvd
    rw [Nat.mul_div_cancel' h6, mul_comm]
  have h7 : 2 * T.card ≤ times x ^ 2 * (times x + 1) := by
    calc 2 * T.card ≤ 2 * (times x * (times x + 1).choose 2) := Nat.mul_le_mul_left 2 (hTc.trans (Nat.mul_le_mul_left _ hW2c))
      _ = times x * (2 * (times x + 1).choose 2) := by ring
      _ = _ := by rw [h5]; ring
  have hTpos : 0 < T.card := Finset.card_pos.2 ⟨_, Finset.mem_image₂_of_mem (memW hι.some) (hW2 hι.some hι.some)⟩
  omega

end Surpyval.DegradationOffsetPeaks

#print axioms Surpyval.DegradationOffsetPeaks.offset_path_peaks
