import Mathlib

/-!
# The age on the scale of an offset

For Theorem 3 of other_measures.rst: `y s d = log (1 + s d) / s`, and `d` for `s = 0`, is the log of the age from the offset on but for a shift and a stretch, with `s = 1 / (m - gamma)`
and `d = x - m`. It is a mean of `d / (1 + s d t)` over `t` from 0 to 1. So it falls as `s` rises, and is convex in `s` for `d > 0` and concave for `d < 0`.
-/

open Real Set MeasureTheory

namespace Surpyval.OtherMeasuresPlotScale

/-- The age on the scale of the offset. -/
noncomputable def y (s d : ℝ) : ℝ := if s = 0 then d else log (1 + s * d) / s

/-- Its slope in `s`. -/
noncomputable def y1 (s d : ℝ) : ℝ := ∫ t in (0 : ℝ)..1, -(d ^ 2 * t) / (1 + s * d * t) ^ 2

lemma inside_pos {s d t : ℝ} (h : 0 < 1 + s * d) (ht : t ∈ Icc (0 : ℝ) 1) : 0 < 1 + s * d * t := by
  rcases le_total 0 (s * d) with h0 | h0
  · have := mul_nonneg h0 ht.1; linarith
  · nlinarith [ht.1, ht.2]

lemma cont0 {s d : ℝ} (h : 0 < 1 + s * d) : ContinuousOn (fun t => d / (1 + s * d * t)) (uIcc 0 1) := by
  rw [uIcc_of_le zero_le_one]
  have c : Continuous fun t : ℝ => 1 + s * d * t := by fun_prop
  exact continuousOn_const.div c.continuousOn fun t ht => (inside_pos h ht).ne'

lemma cont1 {s d : ℝ} (h : 0 < 1 + s * d) : ContinuousOn (fun t => -(d ^ 2 * t) / (1 + s * d * t) ^ 2) (uIcc 0 1) := by
  rw [uIcc_of_le zero_le_one]
  have c0 : Continuous fun t : ℝ => -(d ^ 2 * t) := by fun_prop
  have c : Continuous fun t : ℝ => (1 + s * d * t) ^ 2 := by fun_prop
  exact c0.continuousOn.div c.continuousOn fun t ht => (pow_pos (inside_pos h ht) 2).ne'

lemma y_eq {s d : ℝ} (h : 0 < 1 + s * d) : y s d = ∫ t in (0 : ℝ)..1, d / (1 + s * d * t) := by
  unfold y
  split_ifs with hs
  · simp [hs]
  · have hd : ∀ t ∈ uIcc (0 : ℝ) 1, HasDerivAt (fun t => log (1 + s * d * t) / s) (d / (1 + s * d * t)) t := fun t ht => by
      rw [uIcc_of_le zero_le_one] at ht
      have h1 : HasDerivAt (fun t : ℝ => 1 + s * d * t) (s * d) t := by simpa using ((hasDerivAt_id t).const_mul (s * d)).const_add 1
      have hp := inside_pos h ht
      exact ((h1.log hp.ne').div_const s).congr_deriv (by field_simp)
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd (cont0 h).intervalIntegrable]
    simp

/-- **Two of them are apart by the slope and something of the sign of `d`.** -/
lemma y_apart {s s' d : ℝ} (h : 0 < 1 + s * d) (h' : 0 < 1 + s' * d) :
    y s' d - y s d - (s' - s) * y1 s d = ∫ t in (0 : ℝ)..1, (s' - s) ^ 2 * d ^ 3 * t ^ 2 / ((1 + s' * d * t) * (1 + s * d * t) ^ 2) := by
  rw [y_eq h, y_eq h', y1, ← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_sub (cont0 h').intervalIntegrable (cont0 h).intervalIntegrable,
    ← intervalIntegral.integral_sub ((cont0 h').intervalIntegrable.sub (cont0 h).intervalIntegrable) ((cont1 h).intervalIntegrable.const_mul _)]
  refine intervalIntegral.integral_congr fun t ht => ?_
  rw [uIcc_of_le zero_le_one] at ht
  have a := inside_pos h ht
  have b := inside_pos h' ht
  have key : ∀ A B e : ℝ, A ≠ 0 → B ≠ 0 → B = A + e → d / B - d / A + e * d / A ^ 2 = d * e ^ 2 / (B * A ^ 2) := fun A B e hA hB he => by
    have hAe : A + e ≠ 0 := he ▸ hB
    subst he; field_simp; ring
  have := key _ _ ((s' - s) * d * t) a.ne' b.ne' (by ring)
  calc _ = d / (1 + s' * d * t) - d / (1 + s * d * t) + (s' - s) * d * t * d / (1 + s * d * t) ^ 2 := by ring
    _ = _ := this
    _ = _ := by ring

/-- For an age after `m` it is above each of its tangents, -/
lemma above_tangent {s s' d : ℝ} (h : 0 < 1 + s * d) (h' : 0 < 1 + s' * d) (hd : 0 ≤ d) : y s d + (s' - s) * y1 s d ≤ y s' d := by
  have e := y_apart h h'
  have : 0 ≤ ∫ t in (0 : ℝ)..1, (s' - s) ^ 2 * d ^ 3 * t ^ 2 / ((1 + s' * d * t) * (1 + s * d * t) ^ 2) :=
    intervalIntegral.integral_nonneg zero_le_one fun t ht => by
      have := inside_pos h ht; have := inside_pos h' ht; positivity
  linarith

/-- and for one before it below. -/
lemma below_tangent {s s' d : ℝ} (h : 0 < 1 + s * d) (h' : 0 < 1 + s' * d) (hd : d ≤ 0) : y s' d ≤ y s d + (s' - s) * y1 s d := by
  have e := y_apart h h'
  have : 0 ≤ ∫ t in (0 : ℝ)..1, -((s' - s) ^ 2 * d ^ 3 * t ^ 2 / ((1 + s' * d * t) * (1 + s * d * t) ^ 2)) :=
    intervalIntegral.integral_nonneg zero_le_one fun t ht => by
      have a := inside_pos h ht; have b := inside_pos h' ht
      rw [neg_nonneg]
      refine div_nonpos_of_nonpos_of_nonneg ?_ (by positivity)
      have : d ^ 3 ≤ 0 := Odd.pow_nonpos (by decide) hd
      nlinarith [mul_nonneg (sq_nonneg (s' - s)) (sq_nonneg t)]
  rw [intervalIntegral.integral_neg] at this
  linarith

lemma y1_nonpos {s d : ℝ} (h : 0 < 1 + s * d) : y1 s d ≤ 0 := by
  have : 0 ≤ ∫ t in (0 : ℝ)..1, -(-(d ^ 2 * t) / (1 + s * d * t) ^ 2) := intervalIntegral.integral_nonneg zero_le_one fun t ht => by
    have a := inside_pos h ht; have := ht.1
    rw [neg_div, neg_neg]; positivity
  rw [intervalIntegral.integral_neg] at this
  unfold y1; linarith

/-- It falls as `s` rises. -/
lemma y_falls {s s' d : ℝ} (h : 0 < 1 + s * d) (h' : 0 < 1 + s' * d) (hs : s ≤ s') : y s' d ≤ y s d := by
  rcases le_total 0 d with hd | hd
  · have := above_tangent h' h hd
    nlinarith [y1_nonpos h', mul_nonneg (sub_nonneg.2 hs) (neg_nonneg.2 (y1_nonpos h'))]
  · have := below_tangent h h' hd
    nlinarith [y1_nonpos h, mul_nonneg (sub_nonneg.2 hs) (neg_nonneg.2 (y1_nonpos h))]

/-- The slopes go one way. -/
lemma y1_up {s s' d : ℝ} (h : 0 < 1 + s * d) (h' : 0 < 1 + s' * d) (hs : s ≤ s') (hd : 0 ≤ d) : y1 s d ≤ y1 s' d := by
  rcases hs.eq_or_lt with rfl | hs
  · rfl
  have a := above_tangent h h' hd
  have b := above_tangent h' h hd
  have : 0 < s' - s := sub_pos.2 hs
  nlinarith

lemma y1_down {s s' d : ℝ} (h : 0 < 1 + s * d) (h' : 0 < 1 + s' * d) (hs : s ≤ s') (hd : d ≤ 0) : y1 s' d ≤ y1 s d := by
  rcases hs.eq_or_lt with rfl | hs
  · rfl
  have a := below_tangent h h' hd
  have b := below_tangent h' h hd
  have : 0 < s' - s := sub_pos.2 hs
  nlinarith

/-- **`y1` is the slope.** -/
lemma hasDerivAt_y {s d : ℝ} (h : 0 < 1 + s * d) : HasDerivAt (fun s => y s d) (y1 s d) s := by
  set p := min 1 (1 + s * d) with hp
  have p0 : 0 < p := lt_min one_pos h
  have pt : ∀ t ∈ Icc (0 : ℝ) 1, p ≤ 1 + s * d * t := fun t ht => by
    rcases le_total 0 (s * d) with h0 | h0
    · exact (min_le_left _ _).trans (by have := mul_nonneg h0 ht.1; linarith)
    · exact (min_le_right _ _).trans (by nlinarith [ht.1, ht.2])
  -- near `s` the numbers stay above `p / 2`
  have near : ∀ᶠ s' in nhds s, |s' - s| * |d| ≤ p / 2 := by
    have : Filter.Tendsto (fun s' : ℝ => |s' - s| * |d|) (nhds s) (nhds (|s - s| * |d|)) := by
      exact (Continuous.tendsto (by fun_prop) s)
    rw [sub_self, abs_zero, zero_mul] at this
    exact this.eventually (ge_mem_nhds (by positivity))
  rw [hasDerivAt_iff_isLittleO]
  refine Asymptotics.IsBigO.trans_isLittleO (g := fun s' => (s' - s) ^ 2) (Asymptotics.IsBigO.of_bound (2 * |d| ^ 3 / p ^ 3) ?_) ?_
  · filter_upwards [near] with s' hs'
    have q : ∀ t ∈ Icc (0 : ℝ) 1, p / 2 ≤ 1 + s' * d * t := fun t ht => by
      have e : 1 + s' * d * t = (1 + s * d * t) + (s' - s) * d * t := by ring
      have : |(s' - s) * d * t| ≤ p / 2 := by
        rw [abs_mul, abs_mul, abs_of_nonneg ht.1]
        calc |s' - s| * |d| * t ≤ |s' - s| * |d| * 1 := by gcongr; exact ht.2
          _ ≤ _ := by linarith
      rw [e]; linarith [pt t ht, (abs_le.1 this).1]
    have h' : 0 < 1 + s' * d := by have := q 1 (by norm_num); linarith
    rw [smul_eq_mul, y_apart h h']
    refine (intervalIntegral.norm_integral_le_of_norm_le_const (C := (s' - s) ^ 2 * (2 * |d| ^ 3 / p ^ 3)) fun t ht => ?_).trans (by
      rw [sub_zero, abs_one, mul_one, norm_eq_abs, abs_of_nonneg (sq_nonneg (s' - s)), mul_comm])
    rw [uIoc_of_le zero_le_one] at ht
    have ht' : t ∈ Icc (0 : ℝ) 1 := ⟨ht.1.le, ht.2⟩
    have a := pt t ht'
    have b := q t ht'
    have t2 : t ^ 2 ≤ 1 := pow_le_one₀ ht'.1 ht'.2
    have hD : 0 < (1 + s' * d * t) * (1 + s * d * t) ^ 2 := mul_pos (by linarith) (pow_pos (by linarith) 2)
    have hN : |(s' - s) ^ 2 * d ^ 3 * t ^ 2| = (s' - s) ^ 2 * |d| ^ 3 * t ^ 2 := by
      rw [abs_mul, abs_mul, abs_of_nonneg (sq_nonneg (s' - s)), abs_of_nonneg (sq_nonneg t), abs_pow]
    rw [norm_eq_abs, abs_div, hN, abs_of_pos hD, div_le_iff₀ hD]
    have c : p / 2 * p ^ 2 ≤ (1 + s' * d * t) * (1 + s * d * t) ^ 2 :=
      mul_le_mul b (pow_le_pow_left₀ p0.le a 2) (by positivity) (by linarith)
    calc (s' - s) ^ 2 * |d| ^ 3 * t ^ 2 ≤ (s' - s) ^ 2 * |d| ^ 3 * 1 := by gcongr
      _ = (s' - s) ^ 2 * (2 * |d| ^ 3 / p ^ 3) * (p / 2 * p ^ 2) := by field_simp
      _ ≤ _ := by gcongr
  · exact (Asymptotics.isLittleO_pow_sub_sub s one_lt_two).congr_left fun s' => by rw [norm_eq_abs, sq_abs]

/-- **The chord.** Between two values of `s` it is as far from the chord as a quarter of the length times the difference of the two slopes, at most. -/
lemma chord {s0 s1 k d : ℝ} (h0 : 0 < 1 + s0 * d) (h1 : 0 < 1 + s1 * d) (hs : s0 ≤ s1) (k0 : 0 ≤ k) (k1 : k ≤ 1) :
    |y (s0 + k * (s1 - s0)) d - (y s0 d + k * (y s1 d - y s0 d))| ≤ |(s1 - s0) / 4 * (y1 s1 d - y1 s0 d)| := by
  have hT : 0 ≤ s1 - s0 := sub_nonneg.2 hs
  have h : 0 < 1 + (s0 + k * (s1 - s0)) * d := by
    have : 1 + (s0 + k * (s1 - s0)) * d = (1 - k) * (1 + s0 * d) + k * (1 + s1 * d) := by ring
    rw [this]
    rcases k0.eq_or_lt with rfl | hk
    · simpa using h0
    · have := mul_pos hk h1; have := mul_nonneg (sub_nonneg.2 k1) h0.le; linarith
  have four : k * (1 - k) ≤ 1 / 4 := by nlinarith [sq_nonneg (k - 1 / 2)]
  set f := y (s0 + k * (s1 - s0)) d
  have e0 : s0 + k * (s1 - s0) - s0 = k * (s1 - s0) := by ring
  have e1 : s0 + k * (s1 - s0) - s1 = -((1 - k) * (s1 - s0)) := by ring
  have e2 : s0 - (s0 + k * (s1 - s0)) = -(k * (s1 - s0)) := by ring
  have e3 : s1 - (s0 + k * (s1 - s0)) = (1 - k) * (s1 - s0) := by ring
  have kk := sub_nonneg.2 k1
  rcases le_total 0 d with hd | hd
  · have a0 := above_tangent h0 h hd
    have a1 := above_tangent h1 h hd
    have b0 := above_tangent h h0 hd
    have b1 := above_tangent h h1 hd
    have up := y1_up h0 h1 hs hd
    rw [e0] at a0; rw [e1] at a1; rw [e2] at b0; rw [e3] at b1
    have m0 := mul_le_mul_of_nonneg_left a0 kk
    have m1 := mul_le_mul_of_nonneg_left a1 k0
    have m2 := mul_le_mul_of_nonneg_left b0 kk
    have m3 := mul_le_mul_of_nonneg_left b1 k0
    have w := mul_le_mul_of_nonneg_right four (mul_nonneg hT (sub_nonneg.2 up))
    rw [abs_of_nonneg (mul_nonneg (by linarith) (sub_nonneg.2 up)), abs_le]
    constructor <;> nlinarith
  · have a0 := below_tangent h0 h hd
    have a1 := below_tangent h1 h hd
    have b0 := below_tangent h h0 hd
    have b1 := below_tangent h h1 hd
    have up := y1_down h0 h1 hs hd
    rw [e0] at a0; rw [e1] at a1; rw [e2] at b0; rw [e3] at b1
    have m0 := mul_le_mul_of_nonneg_left a0 kk
    have m1 := mul_le_mul_of_nonneg_left a1 k0
    have m2 := mul_le_mul_of_nonneg_left b0 kk
    have m3 := mul_le_mul_of_nonneg_left b1 k0
    have w := mul_le_mul_of_nonneg_right four (mul_nonneg hT (sub_nonneg.2 up))
    rw [abs_of_nonpos (mul_nonpos_of_nonneg_of_nonpos (by linarith) (sub_nonpos.2 up)), abs_le]
    constructor <;> nlinarith

/-- The slope in closed form, as the package has it. -/
lemma y1_closed {s d : ℝ} (hs : s ≠ 0) (h : 0 < 1 + s * d) : y1 s d = (d / (1 + s * d) - log (1 + s * d) / s) / s := by
  have a := hasDerivAt_y h
  have hd : HasDerivAt (fun s : ℝ => 1 + s * d) d s := by simpa using ((hasDerivAt_id s).mul_const d).const_add 1
  have b : HasDerivAt (fun s => y s d) ((d / (1 + s * d) * s - log (1 + s * d) * 1) / s ^ 2) s := by
    refine ((hd.log h.ne').div (hasDerivAt_id s) hs).congr_of_eventuallyEq ?_
    filter_upwards [isOpen_ne.mem_nhds hs] with s' hs'
    unfold y; rw [ite_eq_right hs']; rfl
  rw [a.unique b]; field_simp

lemma y1_zero (d : ℝ) : y1 0 d = -(d ^ 2) / 2 := by
  unfold y1
  have : ∀ t : ℝ, -(d ^ 2 * t) / (1 + 0 * d * t) ^ 2 = -d ^ 2 * t := fun t => by simp
  simp only [this]
  rw [intervalIntegral.integral_const_mul, integral_id]; ring

end Surpyval.OtherMeasuresPlotScale
