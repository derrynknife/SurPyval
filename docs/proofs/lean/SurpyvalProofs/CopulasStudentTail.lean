import SurpyvalProofs.CopulasStudentRows

/-!
# The tails of the Student law as `nu` tends to 0

`docs/proofs/copulas.rst`, Theorem 9 (b), the second way off. `nu = 1 / p²` with `p ≥ 1`. The page has
the chance above a score to the first order; here the chances above two scores are compared, which needs
no constant.
-/

open Set Filter Topology MeasureTheory

namespace Surpyval.CopulasStudentPath

variable {p : ℝ}

lemma sq_power {q : ℝ} (hq : 0 ≤ q) (s : ℝ) : (q ^ 2) ^ (s / 2) = q ^ s := by
  rw [← Real.rpow_natCast, ← Real.rpow_mul hq]; congr 1; push_cast; ring

/-- `∫ z^(-(nu + 1))` above `y`, with `1 / nu = p²`. -/
lemma power_tail (hp : 0 < p) {y : ℝ} (hy : 0 < y) :
    IntegrableOn (fun z : ℝ => (p * z) ^ (-(1 / p ^ 2 + 1))) (Ioi y) ∧
      ∫ z in Ioi y, (p * z) ^ (-(1 / p ^ 2 + 1)) = p * (p * y) ^ (-(1 / p ^ 2)) := by
  have n : 0 < 1 / p ^ 2 := by positivity
  have a : -(1 / p ^ 2 + 1) < -1 := by linarith
  have e : ∀ z ∈ Ioi y, p ^ (-(1 / p ^ 2 + 1)) * z ^ (-(1 / p ^ 2 + 1)) = (p * z) ^ (-(1 / p ^ 2 + 1)) :=
    fun z hz => (Real.mul_rpow hp.le (hy.trans hz).le).symm
  constructor
  · have i : IntegrableOn (fun z : ℝ => p ^ (-(1 / p ^ 2 + 1)) * z ^ (-(1 / p ^ 2 + 1))) (Ioi y) :=
      (integrableOn_Ioi_rpow_of_lt a hy).const_mul _
    exact i.congr_fun e measurableSet_Ioi
  · rw [← setIntegral_congr_fun measurableSet_Ioi e, integral_const_mul, integral_Ioi_rpow_of_lt a hy,
      Real.mul_rpow hp.le hy.le]
    have h1 : -(1 / p ^ 2 + 1) + 1 = -(1 / p ^ 2) := by ring
    have h2 : p ^ (-(1 / p ^ 2 + 1)) = p ^ (-(1 / p ^ 2)) * p⁻¹ := by
      rw [show -(1 / p ^ 2 + 1) = -(1 / p ^ 2) + -1 by ring, Real.rpow_add hp, Real.rpow_neg_one]
    rw [h1, h2]
    field_simp

lemma arc_power (hp : 0 < p) (z : ℝ) : arc p z = (1 + (p * z) ^ 2) ^ (-(1 / p ^ 2 + 1) / 2) := by
  rw [arc_eq hp.ne', CopulasStudent.curve]
  congr 1
  · field_simp
  · ring

/-- For `z > 0` the curve is below the power, and above half of it from `1 / p` on. -/
lemma arc_le (hp : 0 < p) {z : ℝ} (hz : 0 < z) : arc p z ≤ (p * z) ^ (-(1 / p ^ 2 + 1)) := by
  have q : 0 < p * z := mul_pos hp hz
  have n : 0 < 1 / p ^ 2 := by positivity
  rw [arc_power hp]
  calc (1 + (p * z) ^ 2) ^ (-(1 / p ^ 2 + 1) / 2) ≤ ((p * z) ^ 2) ^ (-(1 / p ^ 2 + 1) / 2) :=
        Real.rpow_le_rpow_of_nonpos (by positivity) (by linarith) (by linarith)
    _ = _ := sq_power q.le _

lemma arc_ge (hp : 1 ≤ p) {z : ℝ} (hz : 1 ≤ p * z) : 1 / 2 * (p * z) ^ (-(1 / p ^ 2 + 1)) ≤ arc p z := by
  have q : 0 < p * z := by linarith
  have p0 : 0 < p := by linarith
  have n : 0 < 1 / p ^ 2 := by positivity
  have n1 : 1 / p ^ 2 ≤ 1 := by rw [div_le_one (by positivity)]; nlinarith
  rw [arc_power p0]
  calc 1 / 2 * (p * z) ^ (-(1 / p ^ 2 + 1))
      ≤ (2 : ℝ) ^ (-(1 / p ^ 2 + 1) / 2) * (p * z) ^ (-(1 / p ^ 2 + 1)) := by
        refine mul_le_mul_of_nonneg_right ?_ (Real.rpow_nonneg q.le _)
        rw [show (1 / 2 : ℝ) = 2 ^ (-1 : ℝ) by rw [Real.rpow_neg_one]; norm_num]
        exact Real.rpow_le_rpow_of_exponent_le (by norm_num) (by linarith)
    _ = (2 * (p * z) ^ 2) ^ (-(1 / p ^ 2 + 1) / 2) := by
        rw [Real.mul_rpow (by norm_num) (sq_nonneg _), sq_power q.le]
    _ ≤ _ := Real.rpow_le_rpow_of_nonpos (by positivity) (by nlinarith) (by linarith)

/-- The curve above `y`. -/
noncomputable def beyond (p y : ℝ) : ℝ := ∫ z in Ioi y, arc p z

lemma over_le (hp : 0 < p) {y : ℝ} (hy : 0 < y) : beyond p y ≤ p * (p * y) ^ (-(1 / p ^ 2)) := by
  obtain ⟨i, e⟩ := power_tail hp hy
  rw [← e]
  exact setIntegral_mono_on (arc_integrable p).integrableOn i measurableSet_Ioi fun z hz =>
    arc_le hp (hy.trans hz)

lemma over_ge (hp : 1 ≤ p) {y : ℝ} (hy : 1 ≤ p * y) : 1 / 2 * (p * (p * y) ^ (-(1 / p ^ 2))) ≤ beyond p y := by
  have p0 : 0 < p := by linarith
  have y0 : 0 < y := by by_contra h; push Not at h; nlinarith
  obtain ⟨i, e⟩ := power_tail p0 y0
  rw [← e, ← integral_const_mul]
  refine setIntegral_mono_on (i.const_mul _) (arc_integrable p).integrableOn measurableSet_Ioi fun z hz => ?_
  have : y < z := hz
  exact arc_ge hp (by nlinarith)

lemma arc_even (p z : ℝ) : arc p (-z) = arc p z := by simp [arc]

lemma law_even (p z : ℝ) : law p (-z) = law p z := by simp only [law, arc_even]

lemma arc_le_one (p z : ℝ) : arc p z ≤ 1 := by
  rw [arc, Real.exp_le_one_iff, neg_nonpos]
  have h : 0 ≤ z ^ 2 * H (p ^ 2 * z ^ 2) := by
    rcases eq_or_ne p 0 with rfl | hp
    · simp [H_zero, sq_nonneg]
    · have p2 : 0 < p ^ 2 := by positivity
      have e : z ^ 2 * H (p ^ 2 * z ^ 2) = Real.log (1 + p ^ 2 * z ^ 2) / p ^ 2 := by
        rw [← mul_H]; field_simp
      rw [e]
      exact div_nonneg (Real.log_nonneg (by nlinarith [mul_nonneg p2.le (sq_nonneg z)])) p2.le
  have : (1 + p ^ 2) * z ^ 2 * H (p ^ 2 * z ^ 2) = (1 + p ^ 2) * (z ^ 2 * H (p ^ 2 * z ^ 2)) := by ring
  rw [this]; positivity

/-- The whole is twice the upper half. -/
lemma total_half (p : ℝ) : ∫ z, arc p z = 2 * beyond p 0 := by
  have h1 : ∫ z in Iic (0 : ℝ), arc p z = beyond p 0 := by
    have := integral_comp_neg_Iic (0 : ℝ) (arc p)
    simp only [arc_even, neg_zero] at this
    exact this
  have h2 := integral_add_compl (μ := volume) (s := Iic (0 : ℝ)) measurableSet_Iic (arc_integrable p)
  rw [compl_Iic, h1] at h2
  rw [← h2, beyond]; ring

lemma over_split (p : ℝ) {a b : ℝ} (hab : a ≤ b) : beyond p a = (∫ z in Ioc a b, arc p z) + beyond p b := by
  rw [beyond, beyond, ← setIntegral_union (by
    rw [disjoint_left]; exact fun x hx hx' => absurd hx' (not_lt.mpr hx.2)) measurableSet_Ioi
    (arc_integrable p).integrableOn (arc_integrable p).integrableOn, Ioc_union_Ioi_eq_Ioi hab]

lemma stretch_le (p : ℝ) {a b : ℝ} (hab : a ≤ b) : ∫ z in Ioc a b, arc p z ≤ b - a := by
  calc ∫ z in Ioc a b, arc p z ≤ ∫ _z in Ioc a b, (1 : ℝ) :=
        setIntegral_mono_on (arc_integrable p).integrableOn (by simp) measurableSet_Ioc fun z _ => arc_le_one p z
    _ = _ := by simp [hab]

/-- The whole is between `p` and `4 p`. -/
lemma total_between (hp : 1 ≤ p) : p ≤ ∫ z, arc p z ∧ ∫ z, arc p z ≤ 4 * p := by
  have p0 : 0 < p := by linarith
  have e1 : p * (1 / p) = 1 := by field_simp
  have i : (0 : ℝ) ≤ 1 / p := by positivity
  have hs := over_split p i
  have nn : 0 ≤ ∫ z in Ioc 0 (1 / p), arc p z := setIntegral_nonneg measurableSet_Ioc fun z _ => (arc_pos p z).le
  have g := over_ge hp (y := 1 / p) e1.ge
  have l := over_le p0 (y := 1 / p) (by positivity)
  have s := stretch_le p i
  rw [e1, Real.one_rpow, mul_one] at g l
  have k : 1 / p ≤ p := by rw [div_le_iff₀ p0]; nlinarith
  rw [total_half]
  constructor <;> linarith

lemma cum_over (p y : ℝ) : 1 - cum p y = beyond p y / ∫ z, arc p z := by
  have h := integral_add_compl (μ := volume) (s := Iic y) measurableSet_Iic (arc_integrable p)
  rw [compl_Iic] at h
  have t := (arc_total p).ne'
  have c : cum p y = (∫ z in Iic y, arc p z) / ∫ z, arc p z := by simp only [cum, law]; rw [integral_div]
  rw [c, beyond]
  field_simp
  linarith

/-! ## Two scores -/

/-- The power `(p y)^nu` is at most one over the chance above `y`. -/
lemma power_le (hp : 1 ≤ p) {y : ℝ} (hy : 0 < y) : (p * y) ^ (1 / p ^ 2) ≤ 1 / (1 - cum p y) := by
  have p0 : 0 < p := by linarith
  have q : 0 < p * y := mul_pos p0 hy
  have a : 0 < 1 - cum p y := by linarith [(cum_mem p y).2]
  have P := Real.rpow_pos_of_pos q (1 / p ^ 2)
  rw [le_div_iff₀ a, cum_over, mul_div_assoc', div_le_one (arc_total p)]
  calc (p * y) ^ (1 / p ^ 2) * beyond p y ≤ (p * y) ^ (1 / p ^ 2) * (p * (p * y) ^ (-(1 / p ^ 2))) :=
        mul_le_mul_of_nonneg_left (over_le p0 hy) P.le
    _ = p := by rw [Real.rpow_neg q.le]; field_simp
    _ ≤ _ := (total_between hp).1

/-- What the page needs of the density of the score `y`: `(1 + y² / nu)^(nu / 2)` is bounded. -/
lemma power_bound (hp : 1 ≤ p) {y a : ℝ} (hy : 0 ≤ y) (ha : 0 < a) (h : a ≤ 1 - cum p y) (a1 : a ≤ 1) :
    (1 + (p * y) ^ 2) ^ (1 / p ^ 2 / 2) ≤ 2 / a := by
  have p0 : 0 < p := by linarith
  have n : 0 < 1 / p ^ 2 := by positivity
  have n1 : 1 / p ^ 2 ≤ 1 := by rw [div_le_one (by positivity)]; nlinarith
  have two : (2 : ℝ) ^ (1 / p ^ 2 / 2) ≤ 2 := by
    calc (2 : ℝ) ^ (1 / p ^ 2 / 2) ≤ 2 ^ (1 : ℝ) := Real.rpow_le_rpow_of_exponent_le (by norm_num) (by linarith)
      _ = 2 := Real.rpow_one 2
  have half : 2 ≤ 2 / a := by rw [le_div_iff₀ ha]; linarith
  rcases le_or_gt (p * y) 1 with k | k
  · calc (1 + (p * y) ^ 2) ^ (1 / p ^ 2 / 2) ≤ 2 ^ (1 / p ^ 2 / 2) :=
          Real.rpow_le_rpow (by positivity) (by nlinarith [mul_nonneg p0.le hy]) (by positivity)
      _ ≤ _ := two.trans half
  · have y0 : 0 < y := by by_contra h; push Not at h; nlinarith
    have q : 0 < p * y := by linarith
    calc (1 + (p * y) ^ 2) ^ (1 / p ^ 2 / 2) ≤ (2 * (p * y) ^ 2) ^ (1 / p ^ 2 / 2) :=
          Real.rpow_le_rpow (by positivity) (by nlinarith) (by positivity)
      _ = 2 ^ (1 / p ^ 2 / 2) * (p * y) ^ (1 / p ^ 2) := by
          rw [Real.mul_rpow (by norm_num) (sq_nonneg _), sq_power q.le]
      _ ≤ 2 * (1 / a) := mul_le_mul two ((power_le hp y0).trans (one_div_le_one_div_of_le ha h))
          (Real.rpow_nonneg q.le _) (by norm_num)
      _ = _ := by ring

/-- **Two scores move apart**: if the chance above `y` is `1 + θ` times that above `x`, then `y / x` is at
most `(1 + θ / 2)^(-1/nu)`. -/
lemma scores_apart (hp : 1 ≤ p) {x y θ : ℝ} (hy : 0 < y) (hyx : y < x) (hx : 1 ≤ p * x) (hθ : 0 < θ)
    (h : (1 + θ) * (1 - cum p x) ≤ 1 - cum p y) : y / x ≤ Real.exp (-(Real.log (1 + θ / 2) * p ^ 2)) := by
  have p0 : 0 < p := by linarith
  have x0 : 0 < x := hy.trans hyx
  have T := arc_total p
  have n : 0 < 1 / p ^ 2 := by positivity
  rw [cum_over, cum_over, mul_div_assoc', div_le_div_iff_of_pos_right T, over_split p hyx.le] at h
  -- between `y` and `x`
  obtain ⟨i1, e1⟩ := power_tail p0 hy
  obtain ⟨i2, e2⟩ := power_tail p0 x0
  have mid : ∫ z in Ioc y x, arc p z ≤ p * (p * y) ^ (-(1 / p ^ 2)) - p * (p * x) ^ (-(1 / p ^ 2)) := by
    have sub : IntegrableOn (fun z : ℝ => (p * z) ^ (-(1 / p ^ 2 + 1))) (Ioc y x) :=
      i1.mono_set Ioc_subset_Ioi_self
    have s : ∫ z in Ioi y, (p * z) ^ (-(1 / p ^ 2 + 1)) = (∫ z in Ioc y x, (p * z) ^ (-(1 / p ^ 2 + 1)))
        + ∫ z in Ioi x, (p * z) ^ (-(1 / p ^ 2 + 1)) := by
      rw [← setIntegral_union (by
        rw [disjoint_left]; exact fun a ha ha' => absurd ha' (not_lt.mpr ha.2)) measurableSet_Ioi sub i2,
        Ioc_union_Ioi_eq_Ioi hyx.le]
    rw [e1, e2] at s
    have m := setIntegral_mono_on (arc_integrable p).integrableOn sub measurableSet_Ioc fun z hz =>
      arc_le p0 (hy.trans hz.1)
    linarith
  have low := over_ge hp hx
  have X := Real.rpow_pos_of_pos (mul_pos p0 x0) (-(1 / p ^ 2))
  have k : (1 + θ / 2) * (p * x) ^ (-(1 / p ^ 2)) ≤ (p * y) ^ (-(1 / p ^ 2)) := by
    have : θ * (1 / 2 * (p * (p * x) ^ (-(1 / p ^ 2)))) ≤ θ * beyond p x := mul_le_mul_of_nonneg_left low hθ.le
    have : p * ((1 + θ / 2) * (p * x) ^ (-(1 / p ^ 2))) ≤ p * (p * y) ^ (-(1 / p ^ 2)) := by linarith
    exact le_of_mul_le_mul_left this p0
  -- `1 + θ/2 ≤ (x / y)^nu`
  have c : 1 + θ / 2 ≤ (x / y) ^ (1 / p ^ 2) := by
    have qx := mul_pos p0 x0
    have qy := mul_pos p0 hy
    rw [Real.rpow_neg qx.le, Real.rpow_neg qy.le, ← div_eq_mul_inv,
      div_le_iff₀ (Real.rpow_pos_of_pos qx _), ← div_eq_inv_mul, ← Real.div_rpow qx.le qy.le] at k
    rwa [mul_div_mul_left _ _ p0.ne'] at k
  have l := Real.log_le_log (by linarith) c
  rw [Real.log_rpow (div_pos x0 hy), Real.log_div x0.ne' hy.ne'] at l
  rw [← Real.log_le_iff_le_exp (div_pos hy x0), Real.log_div hy.ne' x0.ne']
  have p2 : 0 < p ^ 2 := by positivity
  have : Real.log (1 + θ / 2) * p ^ 2 ≤ Real.log x - Real.log y := by
    have := mul_le_mul_of_nonneg_right l p2.le
    have e : 1 / p ^ 2 * (Real.log x - Real.log y) * p ^ 2 = Real.log x - Real.log y := by field_simp
    linarith
  linarith

end Surpyval.CopulasStudentPath
