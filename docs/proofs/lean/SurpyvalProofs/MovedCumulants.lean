import SurpyvalProofs.MovedLaw

/-!
# The cumulants of the moved laws

For a law and two variables in a box (`MovedLaw.lean`): the slopes of the means, of the variances and of the covariance (`Box.deriv_mean_d`, `Box.deriv_mean_e`), and bounds of the third cumulants all over the box from the
four corners (`Box.third`). With `H` the longer side of `0` in `lo ≤ d ≤ hi`, `A ^ 6 ≥ a2 * a4`, `C ^ 6 ≥ b2 * b4` and `R ^ 2 ≥ a2 * b2` they are the products of three of `F = A + H * a2 + p * R` and `Y = C + H * R + p * b2`. These are the numbers `f_3` and `y_3` that SurPyval works out.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval

variable {Ω : Type*} [MeasurableSpace Ω]

section OneLaw

variable {Q : Measure Ω} {X Y : Ω → ℝ}

lemma mono_there [IsFiniteMeasure Q] (mX : Measurable X) (mY : Measurable Y) (hX : Integrable (fun w => X w ^ 4) Q) (hY : Integrable (fun w => Y w ^ 4) Q)
    {i j : ℕ} (hij : i + j ≤ 4) : Integrable (fun w => X w ^ i * Y w ^ j) Q := by
  refine (((integrable_const (1:ℝ)).add hX).add hY).mono' ((mX.pow_const i).mul (mY.pow_const j)).aestronglyMeasurable (Eventually.of_forall fun w => ?_)
  rw [norm_eq_abs]; exact wide_bound (X w) (Y w) hij

lemma cube_mix {x c s A : ℝ} (hx : 0 ≤ x) (hc : 0 ≤ c) (hs : 0 < s) (hA : 0 < A) :
    (x + c) ^ 3 ≤ (1 + c / A) ^ 2 / 2 * (s * x ^ 2 + 1 / s * x ^ 4) + (c * A ^ 2 + 2 * c ^ 2 * A + c ^ 3) := by
  have h3 : x ^ 3 ≤ (s * x ^ 2 + 1 / s * x ^ 4) / 2 := by
    have : 0 ≤ x ^ 2 * (s - x) ^ 2 / s := by positivity
    have e : x ^ 2 * (s - x) ^ 2 / s = s * x ^ 2 + 1 / s * x ^ 4 - 2 * x ^ 3 := by field_simp; ring
    linarith
  have h2 : 3 * x ^ 2 ≤ 2 / A * x ^ 3 + A ^ 2 := by
    have : 0 ≤ (x - A) ^ 2 * (2 * x + A) / A := by positivity
    have e : (x - A) ^ 2 * (2 * x + A) / A = 2 / A * x ^ 3 + A ^ 2 - 3 * x ^ 2 := by field_simp; ring
    linarith
  have h1 : 3 * x ≤ 1 / A ^ 2 * x ^ 3 + 2 * A := by
    have : 0 ≤ (x - A) ^ 2 * (x + 2 * A) / A ^ 2 := by positivity
    have e : (x - A) ^ 2 * (x + 2 * A) / A ^ 2 = 1 / A ^ 2 * x ^ 3 + 2 * A - 3 * x := by field_simp; ring
    linarith
  have k2 := mul_le_mul_of_nonneg_left h2 hc
  have k1 := mul_le_mul_of_nonneg_left h1 (sq_nonneg c)
  have k3 := mul_le_mul_of_nonneg_left h3 (sq_nonneg (1 + c / A))
  have e : (1 + c / A) ^ 2 * x ^ 3 = x ^ 3 + c * (2 / A * x ^ 3) + c ^ 2 * (1 / A ^ 2 * x ^ 3) := by field_simp; ring
  nlinarith

/-- **The third absolute moment about a point** `x` with `|x| ≤ c`, from those of the square and the fourth power. -/
lemma central_cube [IsProbabilityMeasure Q] (mX : Measurable X) (hX : Integrable (fun w => X w ^ 4) Q) {a2 a4 A c x : ℝ} (h2 : ∫ w, X w ^ 2 ∂Q ≤ a2)
    (h4 : ∫ w, X w ^ 4 ∂Q ≤ a4) (hA : 0 < A) (h : a2 * a4 ≤ A ^ 6) (hx : |x| ≤ c) :
    Integrable (fun w => |X w - x| ^ 3) Q ∧ ∫ w, |X w - x| ^ 3 ∂Q ≤ (A + c) ^ 3 := by
  have hc : 0 ≤ c := (abs_nonneg _).trans hx
  have i2 : Integrable (fun w => X w ^ 2) Q := by simpa using mono_there (j := 0) mX mX hX hX (i := 2) (by norm_num)
  have n2 : 0 ≤ a2 := (integral_nonneg fun w => sq_nonneg (X w)).trans h2
  have n4 : 0 ≤ a4 := (integral_nonneg fun w => by positivity).trans h4
  obtain ⟨s, hs, hs'⟩ : ∃ s : ℝ, 0 < s ∧ s * a2 + 1 / s * a4 ≤ 2 * A ^ 3 := by
    rcases n2.eq_or_lt with e | e
    · refine ⟨a4 / A ^ 3 + 1, by positivity, ?_⟩
      rw [← e, mul_zero, zero_add, one_div_mul_eq_div, div_le_iff₀ (by positivity)]
      have : a4 / A ^ 3 * A ^ 3 = a4 := by field_simp
      nlinarith [pow_pos hA 3]
    · refine ⟨A ^ 3 / a2, by positivity, ?_⟩
      have e1 : A ^ 3 / a2 * a2 = A ^ 3 := by field_simp
      have e2 : 1 / (A ^ 3 / a2) * a4 = a2 * a4 / A ^ 3 := by field_simp
      have e3 : a2 * a4 / A ^ 3 ≤ A ^ 3 := by rw [div_le_iff₀ (by positivity)]; linarith [show A ^ 3 * A ^ 3 = A ^ 6 by ring]
      linarith
  have pt : ∀ w, |X w - x| ^ 3 ≤ (1 + c / A) ^ 2 / 2 * (s * X w ^ 2 + 1 / s * X w ^ 4) + (c * A ^ 2 + 2 * c ^ 2 * A + c ^ 3) := fun w => by
    have k := cube_mix (abs_nonneg (X w)) hc hs hA
    rw [sq_abs, show |X w| ^ 4 = X w ^ 4 from Even.pow_abs (by decide) _] at k
    refine le_trans (pow_le_pow_left₀ (abs_nonneg _) ?_ 3) k
    have := abs_sub (X w) x
    linarith
  have ib := (((i2.const_mul s).add (hX.const_mul (1 / s))).const_mul ((1 + c / A) ^ 2 / 2)).add
    (integrable_const (μ := Q) (c * A ^ 2 + 2 * c ^ 2 * A + c ^ 3))
  have il : Integrable (fun w => |X w - x| ^ 3) Q := by
    refine ib.mono' (((mX.sub_const x).abs).pow_const 3).aestronglyMeasurable (Eventually.of_forall fun w => ?_)
    rw [norm_eq_abs, abs_of_nonneg (by positivity)]
    exact pt w
  refine ⟨il, ?_⟩
  have key := integral_mono il ib pt
  have e : ∫ w, ((1 + c / A) ^ 2 / 2 * (s * X w ^ 2 + 1 / s * X w ^ 4) + (c * A ^ 2 + 2 * c ^ 2 * A + c ^ 3)) ∂Q =
      (1 + c / A) ^ 2 / 2 * (s * ∫ w, X w ^ 2 ∂Q + 1 / s * ∫ w, X w ^ 4 ∂Q) + (c * A ^ 2 + 2 * c ^ 2 * A + c ^ 3) := by
    refine (integral_add (((i2.const_mul s).add (hX.const_mul (1 / s))).const_mul _) (integrable_const _)).trans ?_
    refine congrArg₂ (· + ·) ((integral_const_mul _ _).trans (congrArg _ ((integral_add (i2.const_mul s) (hX.const_mul (1 / s))).trans
      (congrArg₂ (· + ·) (integral_const_mul _ _) (integral_const_mul _ _))))) ?_
    simp
  refine (key.trans (le_of_eq e)).trans ?_
  have k : s * ∫ w, X w ^ 2 ∂Q + 1 / s * ∫ w, X w ^ 4 ∂Q ≤ 2 * A ^ 3 :=
    (add_le_add (mul_le_mul_of_nonneg_left h2 hs.le) (mul_le_mul_of_nonneg_left h4 (by positivity))).trans hs'
  have k' := mul_le_mul_of_nonneg_left k (show 0 ≤ (1 + c / A) ^ 2 / 2 by positivity)
  have e' : (1 + c / A) ^ 2 / 2 * (2 * A ^ 3) = A * (A + c) ^ 2 := by field_simp
  rw [e'] at k'
  nlinarith

lemma young3 {a b F B : ℝ} (hF : 0 < F) (hB : 0 < B) : |a ^ 2 * b| ≤ F ^ 2 * B * (2 / 3 * (1 / F ^ 3) * |a| ^ 3 + 1 / 3 * (1 / B ^ 3) * |b| ^ 3) := by
  rw [abs_mul, abs_pow]
  have ha := div_nonneg (abs_nonneg a) hF.le
  have hb := div_nonneg (abs_nonneg b) hB.le
  have k : 3 * ((|a| / F) ^ 2 * (|b| / B)) ≤ 2 * (|a| / F) ^ 3 + (|b| / B) ^ 3 := by
    nlinarith [mul_nonneg (add_nonneg (mul_nonneg zero_le_two ha) hb) (sq_nonneg (|a| / F - |b| / B)), mul_nonneg ha (sq_nonneg (|a| / F - |b| / B))]
  have e : |a| ^ 2 * |b| = F ^ 2 * B * ((|a| / F) ^ 2 * (|b| / B)) := by field_simp
  have e' : F ^ 2 * B * (2 / 3 * (1 / F ^ 3) * |a| ^ 3 + 1 / 3 * (1 / B ^ 3) * |b| ^ 3) = F ^ 2 * B * ((2 * (|a| / F) ^ 3 + (|b| / B) ^ 3) / 3) := by
    field_simp
  rw [e, e']
  exact mul_le_mul_of_nonneg_left (by linarith) (by positivity)

lemma int5 {a b c d e : Ω → ℝ} (ha : Integrable a Q) (hb : Integrable b Q) (hc : Integrable c Q) (hd : Integrable d Q) (he : Integrable e Q) :
    ∫ w, (a w + b w + c w + d w + e w) ∂Q = ∫ w, a w ∂Q + ∫ w, b w ∂Q + ∫ w, c w ∂Q + ∫ w, d w ∂Q + ∫ w, e w ∂Q :=
  (integral_add (((ha.add hb).add hc).add hd) he).trans (congrArg (· + _) ((integral_add ((ha.add hb).add hc) hd).trans (congrArg (· + _) (int3 ha hb hc))))

/-- The third cumulant of `X`, `X` and `Y`, from the moments. -/
noncomputable def thirdCum (Q : Measure Ω) (X Y : Ω → ℝ) : ℝ :=
  ∫ w, X w ^ 2 * Y w ∂Q - 2 * (∫ w, X w ∂Q) * (∫ w, X w * Y w ∂Q) - (∫ w, Y w ∂Q) * (∫ w, X w ^ 2 ∂Q) + 2 * (∫ w, X w ∂Q) ^ 2 * ∫ w, Y w ∂Q

lemma cum_eq [IsProbabilityMeasure Q] (mX : Measurable X) (mY : Measurable Y) (hX : Integrable (fun w => X w ^ 4) Q)
    (hY : Integrable (fun w => Y w ^ 4) Q) : thirdCum Q X Y = ∫ w, (X w - ∫ w, X w ∂Q) ^ 2 * (Y w - ∫ w, Y w ∂Q) ∂Q := by
  set x := ∫ w, X w ∂Q
  set y := ∫ w, Y w ∂Q
  have t : ∀ {i j : ℕ}, i + j ≤ 4 → Integrable (fun w => X w ^ i * Y w ^ j) Q := fun h => mono_there mX mY hX hY h
  have i1 : Integrable (fun w => X w ^ 2 * Y w) Q := by simpa using t (i := 2) (j := 1) (by norm_num)
  have i2 : Integrable (fun w => X w * Y w) Q := by simpa using t (i := 1) (j := 1) (by norm_num)
  have i3 : Integrable (fun w => X w ^ 2) Q := by simpa using t (i := 2) (j := 0) (by norm_num)
  have i4 : Integrable X Q := by simpa using t (i := 1) (j := 0) (by norm_num)
  have i5 : Integrable Y Q := by simpa using t (i := 0) (j := 1) (by norm_num)
  have k := int5 i1 (i2.const_mul (-2 * x)) (i3.const_mul (-y)) ((i4.const_mul (2 * x * y)).add (i5.const_mul (x ^ 2))) (integrable_const (-(x ^ 2 * y)))
  have k' : ∫ w, ((fun w => 2 * x * y * X w) + fun w => x ^ 2 * Y w) w ∂Q = 2 * x * y * x + x ^ 2 * y :=
    (integral_add (i4.const_mul (2 * x * y)) (i5.const_mul (x ^ 2))).trans (congrArg₂ (· + ·) (integral_const_mul _ _) (integral_const_mul _ _))
  rw [k', integral_const_mul, integral_const_mul] at k
  rw [show (fun w => (X w - x) ^ 2 * (Y w - y)) = fun w => X w ^ 2 * Y w + -2 * x * (X w * Y w) + -y * X w ^ 2 +
    ((fun w => 2 * x * y * X w) + fun w => x ^ 2 * Y w) w + -(x ^ 2 * y) from funext fun w => by simp only [Pi.add_apply]; ring, k]
  unfold thirdCum
  simp only [integral_const, probReal_univ, smul_eq_mul, one_mul]
  ring

/-- **A third cumulant** is at most the product of the bounds of the cube roots of the third absolute central moments. -/
lemma cum_le [IsProbabilityMeasure Q] (mX : Measurable X) (mY : Measurable Y) (hX : Integrable (fun w => X w ^ 4) Q)
    (hY : Integrable (fun w => Y w ^ 4) Q) {F B : ℝ} (hF : 0 < F) (hB : 0 < B)
    (kX : Integrable (fun w => |X w - ∫ w, X w ∂Q| ^ 3) Q ∧ ∫ w, |X w - ∫ w, X w ∂Q| ^ 3 ∂Q ≤ F ^ 3)
    (kY : Integrable (fun w => |Y w - ∫ w, Y w ∂Q| ^ 3) Q ∧ ∫ w, |Y w - ∫ w, Y w ∂Q| ^ 3 ∂Q ≤ B ^ 3) : |thirdCum Q X Y| ≤ F ^ 2 * B := by
  rw [cum_eq mX mY hX hY]
  have ib := ((kX.1.const_mul (2 / 3 * (1 / F ^ 3))).add (kY.1.const_mul (1 / 3 * (1 / B ^ 3)))).const_mul (F ^ 2 * B)
  have k := norm_integral_le_of_norm_le (f := fun w => (X w - ∫ w, X w ∂Q) ^ 2 * (Y w - ∫ w, Y w ∂Q)) ib
    (Eventually.of_forall fun w => by rw [norm_eq_abs]; exact young3 hF hB)
  rw [norm_eq_abs] at k
  refine k.trans ?_
  rw [integral_const_mul]
  refine mul_le_of_le_one_right (by positivity) ?_
  refine (le_of_eq (integral_add (kX.1.const_mul _) (kY.1.const_mul _))).trans ?_
  rw [integral_const_mul, integral_const_mul]
  have h1 := mul_le_mul_of_nonneg_left kX.2 (show 0 ≤ 2 / 3 * (1 / F ^ 3) by positivity)
  have h2 := mul_le_mul_of_nonneg_left kY.2 (show 0 ≤ 1 / 3 * (1 / B ^ 3) by positivity)
  have e1 : 2 / 3 * (1 / F ^ 3) * F ^ 3 = 2 / 3 := by field_simp
  have e2 : 1 / 3 * (1 / B ^ 3) * B ^ 3 = 1 / 3 := by field_simp
  linarith

/-- The square of the covariance is at most the product of the mean squares. -/
lemma cov_le [IsProbabilityMeasure Q] (mX : Measurable X) (mY : Measurable Y) (hX : Integrable (fun w => X w ^ 4) Q)
    (hY : Integrable (fun w => Y w ^ 4) Q) {a b R : ℝ} (ha : ∫ w, X w ^ 2 ∂Q ≤ a) (hb : ∫ w, Y w ^ 2 ∂Q ≤ b) (hR : 0 ≤ R) (h : a * b ≤ R ^ 2) :
    |∫ w, X w * Y w ∂Q - (∫ w, X w ∂Q) * ∫ w, Y w ∂Q| ≤ R ∧ 0 ≤ ∫ w, X w ^ 2 ∂Q - (∫ w, X w ∂Q) ^ 2 := by
  have t : ∀ {i j : ℕ}, i + j ≤ 4 → Integrable (fun w => X w ^ i * Y w ^ j) Q := fun h => mono_there mX mY hX hY h
  have i2 : Integrable (fun w => X w * Y w) Q := by simpa using t (i := 1) (j := 1) (by norm_num)
  have i3 : Integrable (fun w => X w ^ 2) Q := by simpa using t (i := 2) (j := 0) (by norm_num)
  have i4 : Integrable X Q := by simpa using t (i := 1) (j := 0) (by norm_num)
  have i5 : Integrable Y Q := by simpa using t (i := 0) (j := 1) (by norm_num)
  have i6 : Integrable (fun w => Y w ^ 2) Q := by simpa using t (i := 0) (j := 2) (by norm_num)
  set x := ∫ w, X w ∂Q with hx
  set y := ∫ w, Y w ∂Q with hy
  have quad : ∀ s r : ℝ, 0 ≤ s ^ 2 * (∫ w, X w ^ 2 ∂Q - x ^ 2) + 2 * s * r * (∫ w, X w * Y w ∂Q - x * y) + r ^ 2 * (∫ w, Y w ^ 2 ∂Q - y ^ 2) := fun s r => by
    have n : 0 ≤ ∫ w, (s * X w + r * Y w - (s * x + r * y)) ^ 2 ∂Q := integral_nonneg fun w => sq_nonneg _
    have k := int5 (i3.const_mul (s ^ 2)) (i2.const_mul (2 * s * r)) (i6.const_mul (r ^ 2))
      ((i4.const_mul (-2 * (s * x + r * y) * s)).add (i5.const_mul (-2 * (s * x + r * y) * r))) (integrable_const ((s * x + r * y) ^ 2))
    have k' : ∫ w, ((fun w => -2 * (s * x + r * y) * s * X w) + fun w => -2 * (s * x + r * y) * r * Y w) w ∂Q =
        -2 * (s * x + r * y) * s * x + -2 * (s * x + r * y) * r * y :=
      (integral_add (i4.const_mul _) (i5.const_mul _)).trans (congrArg₂ (· + ·) (integral_const_mul _ _) (integral_const_mul _ _))
    rw [k', integral_const_mul, integral_const_mul, integral_const_mul] at k
    rw [show (fun w => (s * X w + r * Y w - (s * x + r * y)) ^ 2) = fun w => s ^ 2 * X w ^ 2 + 2 * s * r * (X w * Y w) + r ^ 2 * Y w ^ 2 +
      ((fun w => -2 * (s * x + r * y) * s * X w) + fun w => -2 * (s * x + r * y) * r * Y w) w + (s * x + r * y) ^ 2 from
        funext fun w => by simp only [Pi.add_apply]; ring, k] at n
    simp only [integral_const, probReal_univ, smul_eq_mul, one_mul] at n
    linarith
  have v1 : 0 ≤ ∫ w, X w ^ 2 ∂Q - x ^ 2 := by simpa using quad 1 0
  have v2 : 0 ≤ ∫ w, Y w ^ 2 ∂Q - y ^ 2 := by simpa using quad 0 1
  refine ⟨abs_le_of_sq_le_sq ?_ hR, v1⟩
  set c := ∫ w, X w * Y w ∂Q - x * y
  have d := discrim_le_zero (a := ∫ w, X w ^ 2 ∂Q - x ^ 2) (b := 2 * c) (c := ∫ w, Y w ^ 2 ∂Q - y ^ 2) fun s => by
    have := quad s 1; linarith [this, show s * s = s ^ 2 by ring, show s ^ 2 * (∫ w, X w ^ 2 ∂Q - x ^ 2) + 2 * s * 1 * c = (∫ w, X w ^ 2 ∂Q - x ^ 2) * (s * s) + 2 * c * s by ring]
  unfold discrim at d
  have m : (∫ w, X w ^ 2 ∂Q - x ^ 2) * (∫ w, Y w ^ 2 ∂Q - y ^ 2) ≤ a * b :=
    mul_le_mul (by linarith [sq_nonneg x]) (by linarith [sq_nonneg y]) v2 (by linarith [sq_nonneg x])
  nlinarith

end OneLaw

namespace Box

variable {P : Measure Ω} {f y : Ω → ℝ} {lo hi p a2 a4 b2 b4 : ℝ} (B : Box P f y lo hi p a2 a4 b2 b4)
include B

/-! ### The slopes of the means -/

lemma mean_zero {d e : ℝ} (hd : d ∈ Icc lo hi) (he : e ∈ Icc (-p) p) : mean P f y 0 0 d e = 1 :=
  div_self (by linarith [B.one_le_mo hd he])

lemma contOn_mean_d {i j : ℕ} (hij : i + j ≤ 4) {e : ℝ} (he : e ∈ Icc (-p) p) : ContinuousOn (fun d => mean P f y i j d e) (Icc lo hi) :=
  (B.contOn_mo_d hij he).div (B.contOn_mo_d (by norm_num) he) fun d hd => by linarith [B.one_le_mo hd he]

lemma contOn_mean_e {i j : ℕ} (hij : i + j ≤ 4) {d : ℝ} (hd : d ∈ Icc lo hi) : ContinuousOn (fun e => mean P f y i j d e) (Icc (-p) p) :=
  (B.contOn_mo_e hij hd).div (B.contOn_mo_e (by norm_num) hd) fun e he => by linarith [B.one_le_mo hd he]

lemma deriv_mean_d {i j : ℕ} (hij : i + j ≤ 3) {d e : ℝ} (hd : d ∈ Ioo lo hi) (he : e ∈ Icc (-p) p) :
    HasDerivAt (fun d => mean P f y i j d e) (mean P f y (i + 1) j d e - mean P f y i j d e * mean P f y 1 0 d e) d := by
  have h0 : mo P f y 0 0 d e ≠ 0 := by linarith [B.one_le_mo (Ioo_subset_Icc_self hd) he]
  refine ((B.deriv_mo_d hij hd he).div (B.deriv_mo_d (i := 0) (j := 0) (by norm_num) hd he) h0).congr_deriv ?_
  unfold mean; field_simp

lemma deriv_mean_e {i j : ℕ} (hij : i + j ≤ 3) {d e : ℝ} (hd : d ∈ Icc lo hi) (he : e ∈ Ioo (-p) p) :
    HasDerivAt (fun e => mean P f y i j d e) (mean P f y i (j + 1) d e - mean P f y i j d e * mean P f y 0 1 d e) e := by
  have h0 : mo P f y 0 0 d e ≠ 0 := by linarith [B.one_le_mo hd (Ioo_subset_Icc_self he)]
  refine ((B.deriv_mo_e hij hd he).div (B.deriv_mo_e (i := 0) (j := 0) (by norm_num) hd he) h0).congr_deriv ?_
  unfold mean; field_simp

lemma deriv_log_d {d e : ℝ} (hd : d ∈ Ioo lo hi) (he : e ∈ Icc (-p) p) : HasDerivAt (fun d => log (mo P f y 0 0 d e)) (mean P f y 1 0 d e) d :=
  (B.deriv_mo_d (i := 0) (j := 0) (by norm_num) hd he).log (by linarith [B.one_le_mo (Ioo_subset_Icc_self hd) he])

lemma deriv_log_e {d e : ℝ} (hd : d ∈ Icc lo hi) (he : e ∈ Ioo (-p) p) : HasDerivAt (fun e => log (mo P f y 0 0 d e)) (mean P f y 0 1 d e) e :=
  (B.deriv_mo_e (i := 0) (j := 0) (by norm_num) hd he).log (by linarith [B.one_le_mo hd (Ioo_subset_Icc_self he)])

/-! ### The moved law as a law -/

omit B in
/-- The moved law. -/
noncomputable def law (P : Measure Ω) (f y : Ω → ℝ) (d e : ℝ) : Measure Ω := P.tilted fun w => d * f w + e * y w

lemma law_prob {d e : ℝ} (hd : d ∈ Icc lo hi) (he : e ∈ Icc (-p) p) : IsProbabilityMeasure (law P f y d e) := by
  have := B.prob
  refine isProbabilityMeasure_tilted ?_
  simpa using B.there_box (i := 0) (j := 0) (by norm_num) hd he

omit B in
lemma mean_eq (i j : ℕ) (d e : ℝ) : mean P f y i j d e = ∫ w, f w ^ i * y w ^ j ∂law P f y d e := by
  unfold law mean mo
  rw [integral_tilted]
  simp only [pow_zero, mul_one, smul_eq_mul]
  rw [← integral_div]
  exact integral_congr_ae (Eventually.of_forall fun w => by simp only []; ring)

lemma law_there {i j : ℕ} (hij : i + j ≤ 4) {d e : ℝ} (hd : d ∈ Icc lo hi) (he : e ∈ Icc (-p) p) :
    Integrable (fun w => f w ^ i * y w ^ j) (law P f y d e) := by
  have h0 : Integrable (fun w => exp (d * f w + e * y w)) P := by simpa using B.there_box (i := 0) (j := 0) (by norm_num) hd he
  unfold law
  rw [integrable_tilted_iff h0]
  simpa [smul_eq_mul] using B.there_box hij hd he

lemma mean_facts {d e : ℝ} (hd : d ∈ Icc lo hi) (he : e ∈ Icc (-p) p) : mean P f y 2 0 d e ≤ a2 ∧ mean P f y 4 0 d e ≤ a4 ∧
    mean P f y 0 2 d e ≤ b2 ∧ mean P f y 0 4 d e ≤ b4 :=
  ⟨B.mean_le_corner (by norm_num) (fun w => by positivity) B.hf2 hd he, B.mean_le_corner (by norm_num) (fun w => by positivity) B.hf4 hd he,
    B.mean_le_corner (by norm_num) (fun w => by positivity) B.hy2 hd he, B.mean_le_corner (by norm_num) (fun w => by positivity) B.hy4 hd he⟩

/-- The covariance and the variances all over the box. -/
lemma cov_box {R : ℝ} (hR : 0 ≤ R) (h : a2 * b2 ≤ R ^ 2) {d e : ℝ} (hd : d ∈ Icc lo hi) (he : e ∈ Icc (-p) p) :
    |mean P f y 1 1 d e - mean P f y 1 0 d e * mean P f y 0 1 d e| ≤ R ∧ |mean P f y 2 0 d e - mean P f y 1 0 d e ^ 2| ≤ a2 ∧
      |mean P f y 0 2 d e - mean P f y 0 1 d e ^ 2| ≤ b2 := by
  have := B.law_prob hd he
  obtain ⟨m2, m4, n2, n4⟩ := B.mean_facts hd he
  have i4 : Integrable (fun w => f w ^ 4) (law P f y d e) := by simpa using B.law_there (i := 4) (j := 0) (by norm_num) hd he
  have j4 : Integrable (fun w => y w ^ 4) (law P f y d e) := by simpa using B.law_there (i := 0) (j := 4) (by norm_num) hd he
  have k1 := cov_le B.mf B.my i4 j4 (a := a2) (b := b2) (by simpa [mean_eq] using m2) (by simpa [mean_eq] using n2) hR h
  have k2 := cov_le B.my B.mf j4 i4 (a := b2) (b := a2) (by simpa [mean_eq] using n2) (by simpa [mean_eq] using m2) hR (by linarith)
  have e1 : mean P f y 2 0 d e = ∫ w, f w ^ 2 ∂law P f y d e := by rw [mean_eq]; simp
  have e2 : mean P f y 0 2 d e = ∫ w, y w ^ 2 ∂law P f y d e := by rw [mean_eq]; simp
  have e3 : mean P f y 1 0 d e = ∫ w, f w ∂law P f y d e := by rw [mean_eq]; simp
  have e4 : mean P f y 0 1 d e = ∫ w, y w ∂law P f y d e := by rw [mean_eq]; simp
  have e5 : mean P f y 1 1 d e = ∫ w, f w * y w ∂law P f y d e := by rw [mean_eq]; simp
  rw [← e1, ← e3, ← e5, ← e4] at k1
  rw [← e2, ← e4] at k2
  exact ⟨k1.1, abs_le.mpr ⟨by linarith [k1.2, m2, sq_nonneg (mean P f y 1 0 d e)], by linarith [sq_nonneg (mean P f y 1 0 d e)]⟩,
    abs_le.mpr ⟨by linarith [k2.2, n2, sq_nonneg (mean P f y 0 1 d e)], by linarith [sq_nonneg (mean P f y 0 1 d e)]⟩⟩

end Box

/-- **How far a function can move from 0 on**, if its slope is at most `c |x| ^ n` in size. -/
lemma grow {G g : ℝ → ℝ} {a b c : ℝ} (n : ℕ) (ha : a ≤ 0) (hb : 0 ≤ b) (hc : ContinuousOn G (Icc a b))
    (hd : ∀ x ∈ Ioo a b, HasDerivAt G (g x) x) (hg : ∀ x ∈ Ioo a b, |g x| ≤ c * |x| ^ n) {x : ℝ} (hx : x ∈ Icc a b) :
    |G x - G 0| ≤ c * |x| ^ (n + 1) / (n + 1) := by
  have up : ∀ {G g : ℝ → ℝ} {b : ℝ}, 0 ≤ b → ContinuousOn G (Icc 0 b) → (∀ x ∈ Ioo 0 b, HasDerivAt G (g x) x) → (∀ x ∈ Ioo 0 b, g x ≤ c * x ^ n) →
      G b - G 0 ≤ c * b ^ (n + 1) / (n + 1) := fun {G g b} hb hc hd hg => by
    have n1 : (n:ℝ) + 1 ≠ 0 := by positivity
    have dp : ∀ x : ℝ, HasDerivAt (fun x => c * x ^ (n + 1) / (n + 1)) (c * x ^ n) x := fun x => by
      refine (((hasDerivAt_pow (n + 1) x).const_mul c).div_const _).congr_deriv ?_
      push_cast [Nat.add_sub_cancel]; field_simp
    have m : MonotoneOn (fun x => c * x ^ (n + 1) / (n + 1) - G x) (Icc 0 b) := by
      refine monotoneOn_of_deriv_nonneg (convex_Icc _ _) ((continuous_iff_continuousAt.mpr fun x => (dp x).continuousAt).continuousOn.sub hc) ?_ ?_ <;>
        rw [interior_Icc] <;> intro x hx
      · exact ((dp x).sub (hd x hx)).differentiableAt.differentiableWithinAt
      · have k : HasDerivAt (fun x => c * x ^ (n + 1) / (n + 1) - G x) (c * x ^ n - g x) x := (dp x).sub (hd x hx)
        rw [k.deriv]; linarith [hg x hx]
    have := m ⟨le_rfl, hb⟩ ⟨hb, le_rfl⟩ hb
    simp only [ne_eq, Nat.add_eq_zero_iff, one_ne_zero, and_false, not_false_eq_true, zero_pow, mul_zero, zero_div, zero_sub] at this
    linarith
  rcases le_total 0 x with h | h
  · rw [abs_of_nonneg h]
    have s1 : Icc 0 x ⊆ Icc a b := Icc_subset_Icc ha hx.2
    have s2 : Ioo 0 x ⊆ Ioo a b := Ioo_subset_Ioo ha hx.2
    refine abs_le.mpr ⟨?_, up h (hc.mono s1) (fun t ht => hd t (s2 ht)) fun t ht => ?_⟩
    · have := up h (hc.mono s1).neg (fun t ht => (hd t (s2 ht)).neg) fun t ht => ?_
      · simp only [Pi.neg_apply] at this; linarith
      · have := (abs_le.mp (hg t (s2 ht))).1; rw [abs_of_pos ht.1] at this; linarith
    · have := (abs_le.mp (hg t (s2 ht))).2; rwa [abs_of_pos ht.1] at this
  · rw [abs_of_nonpos h]
    have hc' : ContinuousOn (fun t => G (-t)) (Icc 0 (-x)) := hc.comp continuousOn_neg fun t ht => ⟨by linarith [ht.2, hx.1], by linarith [ht.1]⟩
    have s2 : ∀ t ∈ Ioo 0 (-x), -t ∈ Ioo a b := fun t ht => ⟨by linarith [ht.2, hx.1], by linarith [ht.1]⟩
    have hd' : ∀ t ∈ Ioo 0 (-x), HasDerivAt (fun t => G (-t)) (-g (-t)) t := fun t ht => by
      have := (hd (-t) (s2 t ht)).comp t (hasDerivAt_neg t)
      exact this.congr_deriv (by ring)
    have b' : ∀ t ∈ Ioo 0 (-x), |g (-t)| ≤ c * t ^ n := fun t ht => by
      have := hg (-t) (s2 t ht); rwa [abs_neg, abs_of_pos ht.1] at this
    have h' : 0 ≤ -x := neg_nonneg.mpr h
    refine abs_le.mpr ⟨?_, ?_⟩
    · have := up h' hc'.neg (fun t ht => (hd' t ht).neg) fun t ht => by have := (abs_le.mp (b' t ht)).2; linarith
      simp only [Pi.neg_apply, neg_neg, neg_zero] at this; linarith
    · have := up h' hc' hd' fun t ht => by have := (abs_le.mp (b' t ht)).1; linarith
      simp only [neg_neg, neg_zero] at this; linarith

namespace Box

variable {P : Measure Ω} {f y : Ω → ℝ} {lo hi p a2 a4 b2 b4 : ℝ} (B : Box P f y lo hi p a2 a4 b2 b4)
include B

lemma mean_mid : mean P f y 1 0 0 0 = 0 ∧ mean P f y 0 1 0 0 = 0 := by
  constructor <;> simp [mean, mo, B.f0, B.y0]

omit [MeasurableSpace Ω] B in
lemma abs_side {d H : ℝ} (hl : -lo ≤ H) (hh : hi ≤ H) (hd : d ∈ Icc lo hi) : |d| ≤ H := abs_le.mpr ⟨by linarith [hd.1], by linarith [hd.2]⟩

/-- **How far the means move.** -/
lemma shift {R H : ℝ} (hR : 0 ≤ R) (h : a2 * b2 ≤ R ^ 2) (hl : -lo ≤ H) (hh : hi ≤ H) {d e : ℝ} (hd : d ∈ Icc lo hi) (he : e ∈ Icc (-p) p) :
    |mean P f y 1 0 d e| ≤ H * a2 + p * R ∧ |mean P f y 0 1 d e| ≤ H * R + p * b2 := by
  have m0 := B.mem0
  have p0 := B.p0.le
  have a0 : 0 ≤ a2 := (abs_nonneg _).trans (B.cov_box hR h hd he).2.1
  have b0 : 0 ≤ b2 := (abs_nonneg _).trans (B.cov_box hR h hd he).2.2
  have dH := abs_side hl hh hd
  have ep : |e| ≤ p := abs_le.mpr he
  have s1 := grow 0 B.lo0 B.hi0 (B.contOn_mean_d (i := 1) (j := 0) (by norm_num) m0.2) (fun x hx => B.deriv_mean_d (by norm_num) hx m0.2) (c := a2)
    (fun x hx => by have := (B.cov_box hR h (Ioo_subset_Icc_self hx) m0.2).2.1; rw [sq] at this; simpa using this) hd
  have s2 := grow 0 B.lo0 B.hi0 (B.contOn_mean_d (i := 0) (j := 1) (by norm_num) m0.2) (fun x hx => B.deriv_mean_d (by norm_num) hx m0.2) (c := R)
    (fun x hx => by have := (B.cov_box hR h (Ioo_subset_Icc_self hx) m0.2).1; rw [mul_comm (mean P f y 1 0 x 0)] at this; simpa using this) hd
  have t1 := grow 0 (neg_nonpos.mpr p0) p0 (B.contOn_mean_e (i := 1) (j := 0) (by norm_num) hd) (fun x hx => B.deriv_mean_e (by norm_num) hd hx) (c := R)
    (fun x hx => by have := (B.cov_box hR h hd (Ioo_subset_Icc_self hx)).1; simpa using this) he
  have t2 := grow 0 (neg_nonpos.mpr p0) p0 (B.contOn_mean_e (i := 0) (j := 1) (by norm_num) hd) (fun x hx => B.deriv_mean_e (by norm_num) hd hx) (c := b2)
    (fun x hx => by have := (B.cov_box hR h hd (Ioo_subset_Icc_self hx)).2.2; rw [sq] at this; simpa using this) he
  rw [B.mean_mid.1, sub_zero] at s1
  rw [B.mean_mid.2, sub_zero] at s2
  norm_num at s1 s2 t1 t2
  have q1 := mul_le_mul_of_nonneg_left dH a0
  have q2 := mul_le_mul_of_nonneg_left dH hR
  have q3 := mul_le_mul_of_nonneg_left ep hR
  have q4 := mul_le_mul_of_nonneg_left ep b0
  constructor
  · have := abs_sub_abs_le_abs_sub (mean P f y 1 0 d e) (mean P f y 1 0 d 0); linarith
  · have := abs_sub_abs_le_abs_sub (mean P f y 0 1 d e) (mean P f y 0 1 d 0); linarith

/-- **The third cumulants all over the box** (Theorem 13, "Bounds over the piece"). -/
theorem third {A C R H : ℝ} (hA : 0 ≤ A) (hC : 0 ≤ C) (hR : 0 ≤ R) (h : a2 * b2 ≤ R ^ 2) (h2 : a2 * a4 ≤ A ^ 6) (h3 : b2 * b4 ≤ C ^ 6)
    (hl : -lo ≤ H) (hh : hi ≤ H) {d e : ℝ} (hd : d ∈ Icc lo hi) (he : e ∈ Icc (-p) p) :
    |thirdCum (law P f y d e) f f| ≤ (A + (H * a2 + p * R)) ^ 3 ∧
    |thirdCum (law P f y d e) f y| ≤ (A + (H * a2 + p * R)) ^ 2 * (C + (H * R + p * b2)) ∧
    |thirdCum (law P f y d e) y f| ≤ (C + (H * R + p * b2)) ^ 2 * (A + (H * a2 + p * R)) ∧
    |thirdCum (law P f y d e) y y| ≤ (C + (H * R + p * b2)) ^ 3 := by
  have := B.law_prob hd he
  obtain ⟨m2, m4, n2, n4⟩ := B.mean_facts hd he
  obtain ⟨u, v⟩ := B.shift hR h hl hh hd he
  have u0 := (abs_nonneg _).trans u
  have v0 := (abs_nonneg _).trans v
  have i4 : Integrable (fun w => f w ^ 4) (law P f y d e) := by simpa using B.law_there (i := 4) (j := 0) (by norm_num) hd he
  have j4 : Integrable (fun w => y w ^ 4) (law P f y d e) := by simpa using B.law_there (i := 0) (j := 4) (by norm_num) hd he
  rw [mean_eq] at m2 m4 n2 n4 u v
  simp only [pow_zero, mul_one, one_mul, pow_one] at m2 m4 n2 n4 u v
  set F := H * a2 + p * R
  set Y := H * R + p * b2
  have key : ∀ t : ℝ, 0 < t → |thirdCum (law P f y d e) f f| ≤ (A + t + F) ^ 2 * (A + t + F) ∧ |thirdCum (law P f y d e) f y| ≤ (A + t + F) ^ 2 * (C + t + Y) ∧
      |thirdCum (law P f y d e) y f| ≤ (C + t + Y) ^ 2 * (A + t + F) ∧ |thirdCum (law P f y d e) y y| ≤ (C + t + Y) ^ 2 * (C + t + Y) := fun t ht => by
    have kf := central_cube B.mf i4 m2 m4 (A := A + t) (by linarith) (h2.trans (pow_le_pow_left₀ hA (by linarith) 6)) u
    have ky := central_cube B.my j4 n2 n4 (A := C + t) (by linarith) (h3.trans (pow_le_pow_left₀ hC (by linarith) 6)) v
    have pf : 0 < A + t + F := by linarith
    have py : 0 < C + t + Y := by linarith
    exact ⟨cum_le B.mf B.mf i4 i4 pf pf kf kf, cum_le B.mf B.my i4 j4 pf py kf ky, cum_le B.my B.mf j4 i4 py pf ky kf, cum_le B.my B.my j4 j4 py py ky ky⟩
  have lim : ∀ {q : ℝ} {g : ℝ → ℝ}, Continuous g → (∀ t, 0 < t → q ≤ g t) → q ≤ g 0 := fun {q g} hg hq =>
    ge_of_tendsto ((hg.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))) (eventually_mem_nhdsWithin.mono hq)
  have r1 := lim (by fun_prop) fun t ht => (key t ht).1
  have r2 := lim (by fun_prop) fun t ht => (key t ht).2.1
  have r3 := lim (by fun_prop) fun t ht => (key t ht).2.2.1
  have r4 := lim (by fun_prop) fun t ht => (key t ht).2.2.2
  simp only [add_zero] at r1 r2 r3 r4
  exact ⟨r1.trans (le_of_eq (by ring)), r2, r3, r4.trans (le_of_eq (by ring))⟩

end Box

end Surpyval

#print axioms Surpyval.Box.third
