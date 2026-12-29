import SurpyvalProofs.CopulasStudentEdges

/-!
# The Student-t and the Gaussian copulas together have a best answer

`docs/proofs/copulas.rst`, Theorem 9 (b).
-/

open Set Filter Topology MeasureTheory

namespace Surpyval.CopulasStudentPath

open CopulasAMH (Side)
open CopulasStudent (Tied Plain turn toScore)

/-! ## Rows seen in both, as `nu → 0` -/

lemma base_inv_le_one {p r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (x y : ℝ) : (base p r x y)⁻¹ ≤ 1 := by
  have e := CopulasGauss.one_sub_pos hr
  have : 0 ≤ p ^ 2 * (y - r * x) ^ 2 / ((1 + (p * x) ^ 2) * (1 - r ^ 2)) := by positivity
  exact inv_le_one_of_one_le₀ (by rw [base]; linarith)

/-- If the other score is `k |x|` or more away from `r x`, and `p |x| ≥ 1`. -/
lemma base_inv_le {p r x y k : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (hk : 0 < k) (hx : 1 ≤ (p * x) ^ 2)
    (h : k ^ 2 * x ^ 2 ≤ (y - r * x) ^ 2) : (base p r x y)⁻¹ ≤ 2 / k ^ 2 * (1 - r ^ 2) := by
  have e := CopulasGauss.one_sub_pos hr
  have b : k ^ 2 / (2 * (1 - r ^ 2)) ≤ base p r x y := by
    have : k ^ 2 / (2 * (1 - r ^ 2)) ≤ p ^ 2 * (y - r * x) ^ 2 / ((1 + (p * x) ^ 2) * (1 - r ^ 2)) := by
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      have h1 := mul_le_mul_of_nonneg_left h (sq_nonneg p)
      have h2 : k ^ 2 * (1 + (p * x) ^ 2) ≤ 2 * (p ^ 2 * (y - r * x) ^ 2) := by
        have := mul_le_mul_of_nonneg_left hx (sq_nonneg k)
        nlinarith
      nlinarith [mul_le_mul_of_nonneg_right h2 e.le]
    rw [base]; linarith
  calc (base p r x y)⁻¹ ≤ (k ^ 2 / (2 * (1 - r ^ 2)))⁻¹ := inv_anti₀ (by positivity) b
    _ = _ := by rw [inv_div]; ring

lemma over_power {p : ℝ} (hp : 1 ≤ p) {v : ℝ} (hv : v ∈ Ioo (0 : ℝ) 1) :
    (1 + (p * quant p v) ^ 2) ^ (1 / p ^ 2 / 2) ≤ 2 / (1 - upper v) := by
  have m := upper_mem hv
  have e : (p * quant p v) ^ 2 = (p * |quant p v|) ^ 2 := by rw [mul_pow, mul_pow, sq_abs]
  rw [e]
  refine power_bound hp (abs_nonneg _) (by linarith [m.2]) ?_ (by linarith [m.1])
  rw [quant_abs p hv, quant_spec p m]

/-- A score that is not 0 is above 1 from some `p` on. -/
lemma big_score {U : ℝ} (hU : U ∈ Ioo (1 / 2 : ℝ) 1) {p : ℝ} (hp : 1 ≤ p) (h : 2 / (U - 1 / 2) ≤ p) :
    1 - (U + 1 / 2) / 2 ≤ 1 - cum p 1 ∧ 1 < quant p U := by
  have p0 : 0 < p := by linarith
  have U0 : U ∈ Ioo (0 : ℝ) 1 := ⟨by linarith [hU.1], hU.2⟩
  have d : 0 < U - 1 / 2 := by linarith [hU.1]
  have T := arc_total p
  have low := (total_between hp).1
  have s := over_split p zero_le_one
  have l := stretch_le p zero_le_one
  have k : 1 / p ≤ (U - 1 / 2) / 2 := by
    rw [div_le_iff₀ p0]
    rw [div_le_iff₀ d] at h
    linarith
  have c : 1 / 2 - 1 / p ≤ 1 - cum p 1 := by
    rw [cum_over, le_div_iff₀ T, total_half]
    have : 1 ≤ 1 / p * (2 * beyond p 0) := by
      rw [← total_half, one_div, ← div_eq_inv_mul, le_div_iff₀ p0]; linarith
    linarith
  refine ⟨by linarith, ?_⟩
  rw [← (cum_mono p).lt_iff_lt, quant_spec p U0]
  linarith

/-- A tied row: `c ≤ K / (nu √(1 - r²))`. -/
lemma low_tied {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) : ∃ K > 0, ∀ p ≥ 1, ∀ r ∈ Ioo (-1 : ℝ) 1,
    seenAt p r (quant p u) u ≤ K * p ^ 2 / √(1 - r ^ 2) := by
  obtain ⟨K, K0, hK⟩ := low_bound
  have m := upper_mem hu
  have a : 0 < 1 - upper u := by linarith [m.2]
  refine ⟨K * (2 / (1 - upper u)), by positivity, fun p hp r hr => (hK p hp r hr _ u).trans ?_⟩
  have e0 : 0 < √(1 - r ^ 2) := Real.sqrt_pos.mpr (CopulasGauss.one_sub_pos hr)
  have s : 0 < √(1 + (p * quant p u) ^ 2) := Real.sqrt_pos.mpr (by positivity)
  rw [div_self s.ne', mul_one]
  have R := Real.rpow_nonneg (show 0 ≤ 1 + (p * quant p u) ^ 2 by positivity) (1 / p ^ 2 / 2)
  calc _ ≤ K * p ^ 2 / √(1 - r ^ 2) * 1 * (2 / (1 - upper u)) :=
        mul_le_mul (mul_le_mul_of_nonneg_left (base_inv_le_one hr _ _) (by positivity)) (over_power hp hu) R
          (by positivity)
    _ = _ := by ring

/-- An opposite row that is not tied: `c ≤ K / nu`, for `r ≥ 0`. -/
lemma low_opposite {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) (h2 : u ≠ 1 / 2) : ∃ K > 0, ∃ P ≥ 1, ∀ p ≥ P,
    ∀ r ∈ Ico (0 : ℝ) 1, seenAt p r (quant p u) (1 - u) ≤ K * p ^ 2 := by
  obtain ⟨K, K0, hK⟩ := low_bound
  have m := upper_mem hu
  have a : 0 < 1 - upper u := by linarith [m.2]
  have U : upper u ∈ Ioo (1 / 2 : ℝ) 1 := ⟨lt_of_le_of_ne (upper_half u) (by
    unfold upper; intro h
    rcases max_choice u (1 - u) with e | e
    · rw [e] at h; exact h2 h.symm
    · rw [e] at h; exact h2 (by linarith)), m.2⟩
  have hu' : 1 - u ∈ Ioo (0 : ℝ) 1 := ⟨by linarith [hu.2], by linarith [hu.1]⟩
  have same : upper (1 - u) = upper u := by unfold upper; rw [sub_sub_cancel, max_comm]
  refine ⟨K * 2 * (2 / (1 - upper u)), by positivity, max 1 (2 / (upper u - 1 / 2)), le_max_left _ _,
    fun p hp r hr => ?_⟩
  have p1 : 1 ≤ p := (le_max_left _ _).trans hp
  have r1 : r ∈ Ioo (-1 : ℝ) 1 := ⟨by linarith [hr.1], hr.2⟩
  have e := CopulasGauss.one_sub_pos r1
  have e0 : 0 < √(1 - r ^ 2) := Real.sqrt_pos.mpr e
  have e1 : √(1 - r ^ 2) ≤ 1 := by
    rw [Real.sqrt_le_left zero_le_one]; nlinarith [sq_nonneg r]
  have big := (big_score U p1 ((le_max_right _ _).trans hp)).2
  rw [← quant_abs p hu] at big
  have y : quant p (1 - u) = -quant p u := quant_neg p hu
  have x1 : 1 ≤ (p * quant p u) ^ 2 := by
    have : 1 ≤ p * |quant p u| := by nlinarith
    rw [mul_pow, ← sq_abs (quant p u), ← mul_pow]; nlinarith
  have b := base_inv_le (y := quant p (1 - u)) (k := 1) r1 one_pos x1 (by
    rw [y]
    have : (-quant p u - r * quant p u) ^ 2 = (1 + r) ^ 2 * quant p u ^ 2 := by ring
    rw [this]
    exact mul_le_mul_of_nonneg_right (by nlinarith [hr.1]) (sq_nonneg _))
  refine (hK p p1 r r1 _ (1 - u)).trans ?_
  have s : 0 < √(1 + (p * quant p u) ^ 2) := Real.sqrt_pos.mpr (by positivity)
  have ys : (p * quant p (1 - u)) ^ 2 = (p * quant p u) ^ 2 := by rw [y]; ring
  have o := over_power p1 hu'
  rw [same, ys] at o
  rw [ys, div_self s.ne', mul_one]
  have R := Real.rpow_nonneg (show 0 ≤ 1 + (p * quant p u) ^ 2 by positivity) (1 / p ^ 2 / 2)
  have ee : (1 - r ^ 2) / √(1 - r ^ 2) = √(1 - r ^ 2) := by
    rw [div_eq_iff e0.ne', Real.mul_self_sqrt e.le]
  calc _ ≤ K * p ^ 2 / √(1 - r ^ 2) * (2 / 1 ^ 2 * (1 - r ^ 2)) * (2 / (1 - upper u)) :=
        mul_le_mul (mul_le_mul_of_nonneg_left b (by positivity)) o R (by positivity)
    _ = K * 2 * (2 / (1 - upper u)) * p ^ 2 * ((1 - r ^ 2) / √(1 - r ^ 2)) := by ring
    _ ≤ K * 2 * (2 / (1 - upper u)) * p ^ 2 * 1 := by rw [ee]; exact mul_le_mul_of_nonneg_left e1 (by positivity)
    _ = _ := by ring

/-- A plain row whose first score is the larger in size. -/
lemma low_plain_first {u v : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1)
    (huv : upper v < upper u) : ∃ K > 0, ∃ d > 0, ∃ P ≥ 1, ∀ p ≥ P, ∀ r ∈ Ico (0 : ℝ) 1,
      seenAt p r (quant p u) v ≤ K * p ^ 2 * Real.exp (-(d * p ^ 2)) * √(1 - r ^ 2) := by
  obtain ⟨K, K0, hK⟩ := low_bound
  have mu := upper_mem hu
  have mv := upper_mem hv
  have U : upper u ∈ Ioo (1 / 2 : ℝ) 1 := ⟨(upper_half v).trans_lt huv, mu.2⟩
  have a : 0 < 1 - upper v := by linarith [mv.2]
  -- between the two
  set V := max (upper v) ((upper u + 1 / 2) / 2) with hV
  have V1 : V < upper u := max_lt huv (by linarith [U.1])
  set θ := (1 - V) / (1 - upper u) - 1 with hθ
  have u0 : 0 < 1 - upper u := by linarith [mu.2]
  have θ0 : 0 < θ := by rw [hθ, sub_pos, one_lt_div u0]; linarith
  set d := Real.log (1 + θ / 2) with hd
  have d0 : 0 < d := Real.log_pos (by linarith)
  set P := max (max 1 (2 / (upper u - 1 / 2))) (3 / d) with hP
  refine ⟨K * 32 * (2 / (1 - upper v)) * 2, by positivity, d, d0, P, (le_max_left _ _).trans (le_max_left _ _),
    fun p hp r hr => ?_⟩
  have p1 : 1 ≤ p := ((le_max_left _ _).trans (le_max_left _ _)).trans hp
  have p0 : 0 < p := by linarith
  have r1 : r ∈ Ioo (-1 : ℝ) 1 := ⟨by linarith [hr.1], hr.2⟩
  have e := CopulasGauss.one_sub_pos r1
  have e0 : 0 < √(1 - r ^ 2) := Real.sqrt_pos.mpr e
  obtain ⟨c1, big⟩ := big_score U p1 (((le_max_right _ _).trans (le_max_left _ _)).trans hp)
  set X := quant p (upper u) with hX
  set Y := max (quant p (upper v)) 1 with hY
  have ax : |quant p u| = X := quant_abs p hu
  have ay : |quant p v| ≤ Y := by rw [quant_abs p hv]; exact le_max_left _ _
  have Y1 : 1 ≤ Y := le_max_right _ _
  have cY : 1 - V ≤ 1 - cum p Y := by
    rcases max_choice (quant p (upper v)) 1 with k | k
    · rw [hY, k, quant_spec p mv]; linarith [le_max_left (upper v) ((upper u + 1 / 2) / 2)]
    · rw [hY, k]; linarith [le_max_right (upper v) ((upper u + 1 / 2) / 2)]
  have cX : cum p X = upper u := quant_spec p mu
  have YX : Y < X := by rw [← (cum_mono p).lt_iff_lt, cX]; linarith
  have X1 : 1 ≤ p * X := by nlinarith
  -- the smaller is a share `e^(-d p²)` of the larger
  have ratio : Y / X ≤ Real.exp (-(d * p ^ 2)) := by
    refine scores_apart p1 (by linarith) YX X1 θ0 (le_trans (le_of_eq ?_) cY)
    rw [cX, hθ]; field_simp; ring
  have small : Real.exp (-(d * p ^ 2)) ≤ 1 / 4 := by
    have h3 : 3 ≤ d * p ^ 2 := by
      have : 3 / d ≤ p := (le_max_right _ _).trans hp
      rw [div_le_iff₀ d0] at this
      nlinarith
    have := Real.add_one_le_exp (d * p ^ 2)
    rw [Real.exp_neg, inv_le_comm₀ (Real.exp_pos _) (by norm_num)]
    norm_num; linarith
  have X0 : 0 < X := by linarith
  have YX4 : Y ≤ X / 4 := by
    have := ratio.trans small
    rw [div_le_iff₀ X0] at this; linarith
  have xx : (p * quant p u) ^ 2 = (p * X) ^ 2 := by rw [mul_pow, mul_pow, ← ax, sq_abs]
  -- `b`
  have b : (base p r (quant p u) (quant p v))⁻¹ ≤ 32 * (1 - r ^ 2) := by
    rcases le_or_gt (1 / 2) (1 - r ^ 2) with h | h
    · exact (base_inv_le_one r1 _ _).trans (by linarith)
    · have r2 : 1 / 2 ≤ r := by nlinarith [hr.1]
      have far : X / 4 ≤ |quant p v - r * quant p u| := by
        have t : |r * quant p u| ≤ |quant p v - r * quant p u| + |quant p v| := by
          calc |r * quant p u| = |-(quant p v - r * quant p u) + quant p v| := by congr 1; ring
            _ ≤ _ := (abs_add_le _ _).trans (by rw [abs_neg])
        rw [abs_mul, abs_of_nonneg hr.1, ax] at t
        nlinarith
      have := base_inv_le (y := quant p v) (k := 1 / 4) (x := quant p u) r1 (by norm_num)
        (by rw [xx]; nlinarith) (by
          rw [← sq_abs (quant p u), ax, ← sq_abs (quant p v - r * quant p u)]
          nlinarith)
      calc _ ≤ 2 / (1 / 4) ^ 2 * (1 - r ^ 2) := this
        _ = _ := by norm_num
  -- the root
  have root : √(1 + (p * quant p v) ^ 2) / √(1 + (p * quant p u) ^ 2) ≤ 2 * Real.exp (-(d * p ^ 2)) := by
    have h1 : √(1 + (p * quant p v) ^ 2) ≤ 2 * (p * Y) := by
      rw [Real.sqrt_le_left (by positivity)]
      have k1 : (p * quant p v) ^ 2 ≤ (p * Y) ^ 2 := by
        rw [mul_pow, ← sq_abs (quant p v), mul_pow]
        exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (abs_nonneg _) ay 2) (sq_nonneg p)
      have k2 : 1 ≤ p * Y := by nlinarith
      nlinarith
    have h2 : p * X ≤ √(1 + (p * quant p u) ^ 2) := by
      rw [xx]; exact Real.le_sqrt_of_sq_le (by linarith)
    calc _ ≤ 2 * (p * Y) / (p * X) := div_le_div₀ (by positivity) h1 (by positivity) h2
      _ = 2 * (Y / X) := by field_simp
      _ ≤ _ := by linarith
  have R := Real.rpow_nonneg (show 0 ≤ 1 + (p * quant p v) ^ 2 by positivity) (1 / p ^ 2 / 2)
  have ee : (1 - r ^ 2) / √(1 - r ^ 2) = √(1 - r ^ 2) := by
    rw [div_eq_iff e0.ne', Real.mul_self_sqrt e.le]
  have A0 : 0 ≤ 2 / (1 - upper v) := by positivity
  refine (hK p p1 r r1 _ v).trans ?_
  calc _ ≤ K * p ^ 2 / √(1 - r ^ 2) * (32 * (1 - r ^ 2)) * (2 / (1 - upper v))
        * (2 * Real.exp (-(d * p ^ 2))) :=
        mul_le_mul (mul_le_mul (mul_le_mul_of_nonneg_left b (by positivity)) (over_power p1 hv) R
          (by positivity)) root (by positivity) (by positivity)
    _ = K * 32 * (2 / (1 - upper v)) * 2 * p ^ 2 * Real.exp (-(d * p ^ 2)) * ((1 - r ^ 2) / √(1 - r ^ 2)) := by
        ring
    _ = _ := by rw [ee]

/-- Neither tied nor opposite: the two scores differ in size. -/
lemma upper_ne {u v : ℝ} (h1 : u ≠ v) (h2 : u + v ≠ 1) : upper u ≠ upper v := by
  unfold upper; intro h
  rcases max_choice u (1 - u) with a | a <;> rcases max_choice v (1 - v) with b | b <;> rw [a, b] at h
  · exact h1 h
  · exact h2 (by linarith)
  · exact h2 (by linarith)
  · exact h1 (by linarith)

/-- **A plain row**: `c ≤ (K / nu) e^(-d / nu) √(1 - r²)`, for `r ≥ 0`. -/
lemma low_plain {u v : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1) (h1 : u ≠ v) (h2 : u + v ≠ 1) :
    ∃ K > 0, ∃ d > 0, ∃ P ≥ 1, ∀ p ≥ P, ∀ r ∈ Ico (0 : ℝ) 1,
      seenAt p r (quant p u) v ≤ K * p ^ 2 * Real.exp (-(d * p ^ 2)) * √(1 - r ^ 2) := by
  rcases lt_or_gt_of_ne (upper_ne h1 h2) with h | h
  · obtain ⟨K, K0, d, d0, P, P1, hP⟩ := low_plain_first hv hu h
    refine ⟨K, K0, d, d0, P, P1, fun p hp r hr => ?_⟩
    rw [seen_symm (by linarith : 0 < p).ne' ⟨by linarith [hr.1], hr.2⟩ hu hv]
    exact hP p hp r hr
  · exact low_plain_first hu hv h

end Surpyval.CopulasStudentPath
