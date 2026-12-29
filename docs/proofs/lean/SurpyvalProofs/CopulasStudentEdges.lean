import SurpyvalProofs.CopulasStudentTail

/-!
# How rows seen in both series fall towards the edges

`docs/proofs/copulas.rst`, Theorem 9 (b): the two ways off. `edge_any` and `edge_apart` are for `r → 1`
at a bounded `p` (the first way), and `low_tied`, `low_opposite` and `low_plain` for `nu = 1 / p² → 0`,
for all `0 ≤ r < 1` at once (the second).
-/

open Set Filter Topology MeasureTheory

namespace Surpyval.CopulasStudentPath

open CopulasAMH (Side)

/-! ## Turning a series -/

lemma cum_neg (p z : ℝ) : cum p (-z) = 1 - cum p z := by
  have h : ∫ y in Iic (-z), arc p y = beyond p z := by
    have := integral_comp_neg_Iic (-z) (arc p)
    simp only [arc_even, neg_neg] at this
    exact this
  rw [cum_over, ← h]
  simp only [cum, law]; rw [integral_div]

lemma quant_neg (p : ℝ) {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) : quant p (1 - u) = -quant p u := by
  have hu' : 1 - u ∈ Ioo (0 : ℝ) 1 := ⟨by linarith [hu.2], by linarith [hu.1]⟩
  refine (cum_mono p).injective ?_
  rw [quant_spec p hu', cum_neg, quant_spec p hu]

lemma quant_mono (p : ℝ) {u v : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1) :
    quant p u < quant p v ↔ u < v := by
  rw [← (cum_mono p).lt_iff_lt, quant_spec p hu, quant_spec p hv]

lemma quant_half (p : ℝ) : quant p (1 / 2) = 0 := by
  have := quant_neg p (u := 1 / 2) ⟨by norm_num, by norm_num⟩
  norm_num at this ⊢
  linarith

/-- The larger of `u` and `1 - u`. -/
noncomputable def upper (u : ℝ) : ℝ := max u (1 - u)

lemma upper_mem {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) : upper u ∈ Ioo (0 : ℝ) 1 :=
  ⟨hu.1.trans_le (le_max_left _ _), max_lt hu.2 (by linarith [hu.1])⟩

lemma upper_half (u : ℝ) : 1 / 2 ≤ upper u := by
  unfold upper
  rcases le_total u (1 / 2) with h | h
  · exact le_max_of_le_right (by linarith)
  · exact le_max_of_le_left h

lemma quant_nonneg (p : ℝ) {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) (h : 1 / 2 ≤ u) : 0 ≤ quant p u := by
  rw [← quant_half p]
  by_contra hn
  push Not at hn
  exact absurd ((quant_mono p hu ⟨by norm_num, by norm_num⟩).mp hn) (not_lt.mpr h)

/-- The size of a score is the score of the larger of the two. -/
lemma quant_abs (p : ℝ) {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) : |quant p u| = quant p (upper u) := by
  have hu' : 1 - u ∈ Ioo (0 : ℝ) 1 := ⟨by linarith [hu.2], by linarith [hu.1]⟩
  unfold upper
  rcases le_total u (1 / 2) with h | h
  · rw [max_eq_right (by linarith), ← abs_neg, ← quant_neg p hu,
      abs_of_nonneg (quant_nonneg p hu' (by linarith))]
  · rw [max_eq_left (by linarith), abs_of_nonneg (quant_nonneg p hu h)]

lemma seen_turn (p r x : ℝ) {v : ℝ} (hv : v ∈ Ioo (0 : ℝ) 1) :
    seenAt p (-r) x v = seenAt p r x (1 - v) := by
  have e : place p (-r) x v = -place p r x (1 - v) := by
    simp only [place, width, quant_neg p hv, neg_sq]; ring
  simp only [seenAt, e, quant_neg p hv, law_even]
  simp only [width, neg_sq]

/-- The two series can change places. -/
lemma seen_symm {p r : ℝ} (hp : p ≠ 0) (hr : r ∈ Ioo (-1 : ℝ) 1) {u v : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1)
    (hv : v ∈ Ioo (0 : ℝ) 1) : seenAt p r (quant p u) v = seenAt p r (quant p v) u := by
  have n : 0 < 1 / p ^ 2 := by positivity
  have a := row_student hp hr (s := .seen u) (t := .seen v) hu hv
  have b := row_student hp hr (s := .seen v) (t := .seen u) hv hu
  simp only [row, CopulasStudent.toScore, CopulasStudent.like] at a b
  rw [a, b]
  have s := CopulasStudent.pair_symm n hr (CopulasStudent.score (1 / p ^ 2) u) (CopulasStudent.score (1 / p ^ 2) v)
  simp only [CopulasStudent.pair] at s
  have d1 := (CopulasStudent.dens_pos n (CopulasStudent.score (1 / p ^ 2) u)).ne'
  have d2 := (CopulasStudent.dens_pos n (CopulasStudent.score (1 / p ^ 2) v)).ne'
  rw [div_eq_div_iff d2 d1]; linarith

/-! ## The law of one score given the other -/

lemma step_sq (p : ℝ) : step p ^ 2 = p ^ 2 / (1 + p ^ 2) := by
  rw [step, div_pow, Real.sq_sqrt (by positivity)]

lemma step_small (p : ℝ) : step p ^ 2 < 1 := by
  rw [step_sq, div_lt_one (by positivity)]; linarith

/-- One number that the whole of the curve is nowhere below, for these laws. -/
lemma least_total : ∃ i > 0, ∀ p, i ≤ ∫ z, arc (step p) z := by
  obtain ⟨m, hm, best⟩ := (isCompact_Icc (a := (-1 : ℝ)) (b := 1)).exists_isMinOn ⟨0, by norm_num, by norm_num⟩
    total_cont.continuousOn
  refine ⟨_, arc_total m, fun p => best ?_⟩
  have := step_small p
  exact abs_le.mp ((sq_le_one_iff_abs_le_one _).mp this.le)

/-- The curve is below `1 / (1 + w² / 2)` for `q² ≤ 1`. -/
lemma arc_far {q : ℝ} (hq : q ^ 2 ≤ 1) (w : ℝ) : arc q w ≤ 1 / (1 + w ^ 2 / 2) := by
  have b : 0 < 1 + w ^ 2 / 2 := by positivity
  rw [arc, one_div, ← Real.exp_log b, ← Real.exp_neg]
  refine Real.exp_le_exp.mpr (neg_le_neg ?_)
  rcases eq_or_ne q 0 with rfl | h
  · simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_mul, H_zero, add_zero, one_mul,
      mul_one]
    linarith [Real.log_le_sub_one_of_pos b]
  · have q2 : 0 < q ^ 2 := by positivity
    have pos : 0 < 1 + q ^ 2 * w ^ 2 := by positivity
    set m := (1 + 1 / q ^ 2) / 2 with hm
    have m1 : 1 ≤ m := by
      have : 1 ≤ 1 / q ^ 2 := by rw [le_div_iff₀ q2]; linarith
      rw [hm]; linarith
    have e : (1 + q ^ 2) * w ^ 2 * H (q ^ 2 * w ^ 2) / 2 = m * Real.log (1 + q ^ 2 * w ^ 2) := by
      rw [← mul_H, hm]; generalize H _ = k; field_simp; ring
    rw [e, ← Real.log_rpow pos]
    refine Real.log_le_log b (le_trans ?_ (one_add_mul_self_le_rpow_one_add (by nlinarith [mul_nonneg q2.le (sq_nonneg w)]) m1))
    have : m * (q ^ 2 * w ^ 2) = (1 + q ^ 2) * w ^ 2 / 2 := by rw [hm]; field_simp; ring
    rw [this]; nlinarith [mul_nonneg q2.le (sq_nonneg w)]

/-! ## The first way: `r → 1` at a bounded `p` -/

lemma scores_bounded (P : ℝ) {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) : ∃ M > 0, ∀ p ∈ Icc (0 : ℝ) P, |quant p u| ≤ M := by
  obtain ⟨M, hM⟩ := (isCompact_Icc (a := (0 : ℝ)) (b := P)).exists_bound_of_continuousOn (quant_cont hu).continuousOn
  exact ⟨max M 1, by positivity, fun p hp => (hM p hp).trans (le_max_left _ _)⟩

lemma least_on {P : ℝ} (hP : 0 ≤ P) {f : ℝ → ℝ} (hf : Continuous f) (pos : ∀ p, 0 < f p) :
    ∃ m > 0, ∀ p ∈ Icc (0 : ℝ) P, m ≤ f p := by
  obtain ⟨m, hm, best⟩ := (isCompact_Icc (a := (0 : ℝ)) (b := P)).exists_isMinOn ⟨0, le_rfl, hP⟩ hf.continuousOn
  exact ⟨_, pos m, fun p hp => best hp⟩

lemma width_low {p P r x : ℝ} (hp : p ∈ Icc (0 : ℝ) P) (hr : r ∈ Ioo (-1 : ℝ) 1) :
    √(1 - r ^ 2) / √(1 + P ^ 2) ≤ width p r x := by
  have e := CopulasGauss.one_sub_pos hr
  have h : p ^ 2 ≤ P ^ 2 := pow_le_pow_left₀ hp.1 hp.2 2
  rw [width, ← Real.sqrt_div e.le]
  refine Real.sqrt_le_sqrt (div_le_div₀ (by positivity) ?_ (by positivity) (by linarith))
  nlinarith [mul_nonneg (mul_nonneg (sq_nonneg p) (sq_nonneg x)) e.le]

lemma width_high {p P r x M : ℝ} (hp : p ∈ Icc (0 : ℝ) P) (hr : r ∈ Ioo (-1 : ℝ) 1) (hx : |x| ≤ M) :
    width p r x ≤ √(1 + P ^ 2 * M ^ 2) * √(1 - r ^ 2) := by
  have e := CopulasGauss.one_sub_pos hr
  have h : p ^ 2 ≤ P ^ 2 := pow_le_pow_left₀ hp.1 hp.2 2
  have h2 : x ^ 2 ≤ M ^ 2 := by rw [← sq_abs x]; exact pow_le_pow_left₀ (abs_nonneg x) hx 2
  rw [width, ← Real.sqrt_mul (by positivity)]
  refine Real.sqrt_le_sqrt ?_
  rw [div_le_iff₀ (by positivity)]
  have k : p ^ 2 * x ^ 2 ≤ P ^ 2 * M ^ 2 := mul_le_mul h h2 (sq_nonneg _) (sq_nonneg _)
  have : (1 + p ^ 2 * x ^ 2) * (1 - r ^ 2) ≤ (1 + P ^ 2 * M ^ 2) * (1 - r ^ 2) :=
    mul_le_mul_of_nonneg_right (by linarith) e.le
  nlinarith [mul_nonneg (mul_nonneg (show 0 ≤ 1 + P ^ 2 * M ^ 2 by positivity) e.le) (sq_nonneg p)]

/-- Any row seen in both series, at a bounded `p`: at most a number over `√(1 - r²)`. -/
lemma edge_any {P : ℝ} (hP : 0 ≤ P) {u v : ℝ} (hv : v ∈ Ioo (0 : ℝ) 1) : ∃ K > 0, ∀ p ∈ Icc (0 : ℝ) P,
    ∀ r ∈ Ioo (-1 : ℝ) 1, seenAt p r (quant p u) v ≤ K / √(1 - r ^ 2) := by
  obtain ⟨i, i0, hi⟩ := least_total
  obtain ⟨l, l0, hl⟩ := least_on hP (over_cont hv) fun p => law_pos _ _
  have s0 : 0 < √(1 + P ^ 2) := Real.sqrt_pos.mpr (by positivity)
  refine ⟨1 / i * √(1 + P ^ 2) / l, by positivity, fun p hp r hr => ?_⟩
  have e0 : 0 < √(1 - r ^ 2) := Real.sqrt_pos.mpr (CopulasGauss.one_sub_pos hr)
  have w := width_low (x := quant p u) hp hr
  have w0 : 0 < √(1 - r ^ 2) / √(1 + P ^ 2) := by positivity
  have a : law (step p) (place p r (quant p u) v) ≤ 1 / i :=
    div_le_div₀ zero_le_one (arc_le_one _ _) i0 (hi p)
  have a0 := (law_pos (step p) (place p r (quant p u) v)).le
  calc seenAt p r (quant p u) v ≤ 1 / i / (√(1 - r ^ 2) / √(1 + P ^ 2)) / l :=
        div_le_div₀ (by positivity) (div_le_div₀ (by positivity) a w0 w) l0 (hl p hp)
    _ = _ := by field_simp

/-- A row with `u ≠ v`, at a bounded `p` and near `r = 1`: at most a number times `√(1 - r²)`. -/
lemma edge_apart {P : ℝ} (hP : 0 ≤ P) {u v : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1)
    (huv : u ≠ v) : ∃ K > 0, ∃ c ∈ Ioo (0 : ℝ) 1, ∀ p ∈ Icc (0 : ℝ) P, ∀ r ∈ Ioo c 1,
      seenAt p r (quant p u) v ≤ K * √(1 - r ^ 2) := by
  obtain ⟨i, i0, hi⟩ := least_total
  obtain ⟨l, l0, hl⟩ := least_on hP (over_cont hv) fun p => law_pos _ _
  obtain ⟨M, M0, hM⟩ := scores_bounded P hu
  obtain ⟨d, d0, hd⟩ := least_on (f := fun p => |quant p v - quant p u|) hP
    ((quant_cont hv).sub (quant_cont hu)).abs fun p => by
      refine abs_pos.mpr (sub_ne_zero.mpr fun h => huv ?_)
      have := congrArg (cum p) h
      rw [quant_spec p hu, quant_spec p hv] at this; exact this.symm
  set c := max (1 / 2) (1 - d / (2 * M)) with hc
  have c1 : c < 1 := max_lt (by norm_num) (by have : 0 < d / (2 * M) := by positivity
                                              linarith)
  set S := √(1 + P ^ 2 * M ^ 2)
  have S0 : 0 < S := Real.sqrt_pos.mpr (by positivity)
  refine ⟨8 * S / (i * d ^ 2 * l), by positivity, c, ⟨lt_of_lt_of_le (by norm_num) (le_max_left _ _), c1⟩,
    fun p hp r hr => ?_⟩
  have r1 : r ∈ Ioo (-1 : ℝ) 1 := ⟨by linarith [hr.1, le_max_left (1 / 2 : ℝ) (1 - d / (2 * M))], hr.2⟩
  have e0 : 0 < √(1 - r ^ 2) := Real.sqrt_pos.mpr (CopulasGauss.one_sub_pos r1)
  set x := quant p u
  set y := quant p v
  have hx := hM p hp
  have w0 := width_pos p r1 x
  have wh := width_high hp r1 hx
  -- `|y - r x| ≥ d / 2`
  have far : d / 2 ≤ |y - r * x| := by
    have k1 : (1 - r) * |x| ≤ d / 2 := by
      have a : 1 - r ≤ d / (2 * M) := by linarith [hr.1, le_max_right (1 / 2 : ℝ) (1 - d / (2 * M))]
      calc (1 - r) * |x| ≤ d / (2 * M) * M := mul_le_mul a hx (abs_nonneg _) (by positivity)
        _ = d / 2 := by field_simp
    have k2 : |y - x| ≤ |y - r * x| + (1 - r) * |x| := by
      calc |y - x| = |(y - r * x) + (-(1 - r)) * x| := by congr 1; ring
        _ ≤ |y - r * x| + |(-(1 - r)) * x| := abs_add_le _ _
        _ = _ := by rw [abs_mul, abs_neg, abs_of_pos (by linarith [hr.2] : 0 < 1 - r)]
    linarith [hd p hp]
  have sq : d ^ 2 / 4 ≤ (y - r * x) ^ 2 := by
    rw [← sq_abs (y - r * x)]; nlinarith
  have a : arc (step p) (place p r x v) ≤ 2 * width p r x ^ 2 / (d ^ 2 / 4) := by
    refine (arc_far (step_small p).le _).trans ?_
    have e : place p r x v ^ 2 = (y - r * x) ^ 2 / width p r x ^ 2 := by rw [place, div_pow]
    rw [e, div_le_div_iff₀ (by positivity) (by positivity)]
    have : 2 * width p r x ^ 2 * (1 + (y - r * x) ^ 2 / width p r x ^ 2 / 2)
        = 2 * width p r x ^ 2 + (y - r * x) ^ 2 := by field_simp
    rw [this]; nlinarith [sq_nonneg (width p r x)]
  calc seenAt p r x v ≤ 2 * width p r x ^ 2 / (d ^ 2 / 4) / i / width p r x / l :=
        div_le_div₀ (by positivity) (div_le_div_of_nonneg_right
          (div_le_div₀ (by positivity) a i0 (hi p)) w0.le) l0 (hl p hp)
    _ = 8 / (i * d ^ 2 * l) * width p r x := by field_simp; ring
    _ ≤ 8 / (i * d ^ 2 * l) * (S * √(1 - r ^ 2)) := mul_le_mul_of_nonneg_left wh (by positivity)
    _ = _ := by ring

/-! ## The second way: `nu → 0` -/

/-- What is under the power in the density of one score given the other. -/
noncomputable def base (p r x y : ℝ) : ℝ := 1 + p ^ 2 * (y - r * x) ^ 2 / ((1 + (p * x) ^ 2) * (1 - r ^ 2))

/-- The density, as on the page, but for a number: `(1 / nu) (1 - r²)^(-1/2) b^(-1) (1 + y² / nu)^(nu/2)`
times the root of `(nu + y²) / (nu + x²)`. -/
lemma low_bound : ∃ K > 0, ∀ p ≥ 1, ∀ r ∈ Ioo (-1 : ℝ) 1, ∀ x v : ℝ, seenAt p r x v
    ≤ K * p ^ 2 / √(1 - r ^ 2) * (base p r x (quant p v))⁻¹ * (1 + (p * quant p v) ^ 2) ^ (1 / p ^ 2 / 2)
      * (√(1 + (p * quant p v) ^ 2) / √(1 + (p * x) ^ 2)) := by
  obtain ⟨i, i0, hi⟩ := least_total
  refine ⟨8 / i, by positivity, fun p hp r hr x v => ?_⟩
  have p0 : 0 < p := by linarith
  have e := CopulasGauss.one_sub_pos hr
  have e0 : 0 < √(1 - r ^ 2) := Real.sqrt_pos.mpr e
  set y := quant p v
  have Y : 0 < 1 + (p * y) ^ 2 := by positivity
  have X : 0 < 1 + (p * x) ^ 2 := by positivity
  have sX : 0 < √(1 + (p * x) ^ 2) := Real.sqrt_pos.mpr X
  have sY : 0 < √(1 + (p * y) ^ 2) := Real.sqrt_pos.mpr Y
  have B : 1 ≤ base p r x y := by
    have : 0 ≤ p ^ 2 * (y - r * x) ^ 2 / ((1 + (p * x) ^ 2) * (1 - r ^ 2)) := by positivity
    rw [base]; linarith
  have w0 := width_pos p hr x
  have we : width p r x = √(1 + (p * x) ^ 2) * √(1 - r ^ 2) / √(1 + p ^ 2) := by
    rw [width, Real.sqrt_div (by positivity), Real.sqrt_mul (by positivity)]; congr 3; ring
  -- the law of one given the other
  have a : arc (step p) (place p r x v) ≤ (base p r x y)⁻¹ := by
    have q0 : step p ≠ 0 := (step_eq p0.ne').1
    have q2 : 0 < step p ^ 2 := by positivity
    have b : 1 + step p ^ 2 * place p r x v ^ 2 = base p r x y := by
      have w2 : width p r x ^ 2 = (1 + p ^ 2 * x ^ 2) * (1 - r ^ 2) / (1 + p ^ 2) :=
        Real.sq_sqrt (by positivity)
      rw [place, div_pow, w2, step_sq, base]
      have : 0 < 1 + p ^ 2 * x ^ 2 := by positivity
      have h2 : (p * x) ^ 2 = p ^ 2 * x ^ 2 := by ring
      rw [h2]; field_simp; rfl
    have ex : (1 + step p ^ 2) * place p r x v ^ 2 * H (step p ^ 2 * place p r x v ^ 2) / 2
        = (1 + 1 / step p ^ 2) / 2 * Real.log (base p r x y) := by
      rw [← b, ← mul_H]; generalize H _ = k; field_simp; ring
    rw [arc, ex, ← Real.exp_log (show 0 < (base p r x y)⁻¹ by positivity), Real.log_inv]
    refine Real.exp_le_exp.mpr (neg_le_neg ?_)
    have m1 : 1 ≤ (1 + 1 / step p ^ 2) / 2 := by
      have : 1 ≤ 1 / step p ^ 2 := by rw [le_div_iff₀ q2]; linarith [step_small p]
      linarith
    exact le_mul_of_one_le_left (Real.log_nonneg B) m1
  have ae : arc p y = ((1 + (p * y) ^ 2) ^ (1 / p ^ 2 / 2) * √(1 + (p * y) ^ 2))⁻¹ := by
    rw [arc_power p0, Real.sqrt_eq_rpow, ← Real.rpow_add Y, ← Real.rpow_neg Y.le]; congr 1; ring
  have R0 : 0 < (1 + (p * y) ^ 2) ^ (1 / p ^ 2 / 2) := Real.rpow_pos_of_pos Y _
  have T := (total_between hp).2
  have T0 := arc_total p
  have pp : p * √(1 + p ^ 2) ≤ 2 * p ^ 2 := by
    have : √(1 + p ^ 2) ≤ 2 * p := by
      rw [Real.sqrt_le_left (by positivity)]; nlinarith
    nlinarith
  have s1 : 0 < √(1 + p ^ 2) := Real.sqrt_pos.mpr (by positivity)
  have B0 : 0 < (base p r x y)⁻¹ := by positivity
  calc seenAt p r x v = arc (step p) (place p r x v) / (∫ z, arc (step p) z) / width p r x
        * ((∫ z, arc p z) * ((1 + (p * y) ^ 2) ^ (1 / p ^ 2 / 2) * √(1 + (p * y) ^ 2))) := by
        simp only [seenAt, law]
        rw [ae]
        field_simp
    _ ≤ (base p r x y)⁻¹ / i / width p r x
        * (4 * p * ((1 + (p * y) ^ 2) ^ (1 / p ^ 2 / 2) * √(1 + (p * y) ^ 2))) := by
        refine mul_le_mul (div_le_div_of_nonneg_right (div_le_div₀ B0.le a i0 (hi p)) w0.le)
          (mul_le_mul_of_nonneg_right T (by positivity)) (by positivity) (by positivity)
    _ = 4 / i * (p * √(1 + p ^ 2)) * ((base p r x y)⁻¹ / √(1 - r ^ 2) * (1 + (p * y) ^ 2) ^ (1 / p ^ 2 / 2)
        * (√(1 + (p * y) ^ 2) / √(1 + (p * x) ^ 2))) := by
        rw [we]; field_simp
    _ ≤ 4 / i * (2 * p ^ 2) * ((base p r x y)⁻¹ / √(1 - r ^ 2) * (1 + (p * y) ^ 2) ^ (1 / p ^ 2 / 2)
        * (√(1 + (p * y) ^ 2) / √(1 + (p * x) ^ 2))) :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left pp (by positivity)) (by positivity)
    _ = _ := by ring

end Surpyval.CopulasStudentPath
