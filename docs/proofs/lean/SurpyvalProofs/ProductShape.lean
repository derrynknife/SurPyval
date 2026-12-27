import SurpyvalProofs.GuardedShape

/-!
# The Weibull shape as a product

Theorem 6 of `docs/proofs/weibull_direct_looks.rst`: near the best shape Newton's factors, and Halley's, lead to it, each time with at least twice, or three times, as many right digits. The page takes
the shape as a complex number. Here it stays real: the slopes of `h = log (b U(b))` in the log of the shape are bounded by the first four moments of `b u` (`near_moments`), and that gives
constants that are smaller than the page's (`newton_factor_near`, `halley_factor_near`). `R` is `ν b* M`: the number of units to a failure, times the best shape, times the largest `u`.
-/

open Real Set Filter Topology Finset

namespace Surpyval

/-! ## One step, for any function -/

section Steps

variable {h h1 h2 h3 : ℝ → ℝ} {a r C C3 : ℝ} (d0 : ∀ x ∈ Set.Icc (a - r) (a + r), HasDerivAt h (h1 x) x) (d1 : ∀ x ∈ Set.Icc (a - r) (a + r), HasDerivAt h1 (h2 x) x)
  (d2 : ∀ x ∈ Set.Icc (a - r) (a + r), HasDerivAt h2 (h3 x) x) (ha : h a = 0) (p1 : ∀ x ∈ Set.Icc (a - r) (a + r), 0 < h1 x)
  (b2 : ∀ x ∈ Set.Icc (a - r) (a + r), |h2 x| ≤ C * h1 x) (b3 : ∀ x ∈ Set.Icc (a - r) (a + r), |h3 x| ≤ C3 * h1 x) (hC : C * r ≤ 0.06)

include d0 d1 ha p1 b2 hC

/-- `h / h'` is not far from the distance. -/
lemma ratio_near {x : ℝ} (hx : x ∈ Set.Icc (a - r) (a + r)) : |h x / h1 x| ≤ 1.07 * |x - a| := by
  have hr : 0 ≤ r := by linarith [hx.1, hx.2]
  have ha' : a ∈ Set.Icc (a - r) (a + r) := ⟨by linarith, by linarith⟩
  have hxr : |x - a| ≤ r := abs_le.mpr ⟨by linarith [hx.1], by linarith [hx.2]⟩
  -- the slope changes little
  have lg : ∀ y ∈ Set.uIcc a x, h1 y ≤ 1.07 * h1 x := by
    intro y hy
    have hyI : y ∈ Set.Icc (a - r) (a + r) := (Set.uIcc_subset_Icc ha' hx) hy
    have k := (convex_uIcc a x).norm_image_sub_le_of_norm_hasDerivWithin_le (f := fun x => log (h1 x)) (f' := fun x => h2 x / h1 x) (C := C)
      (fun z hz => ((d1 z ((Set.uIcc_subset_Icc ha' hx) hz)).log (p1 z ((Set.uIcc_subset_Icc ha' hx) hz)).ne').hasDerivWithinAt)
      (fun z hz => by
        have hzI := (Set.uIcc_subset_Icc ha' hx) hz
        rw [Real.norm_eq_abs, abs_div, abs_of_pos (p1 z hzI), div_le_iff₀ (p1 z hzI)]; exact b2 z hzI) Set.right_mem_uIcc hy
    rw [Real.norm_eq_abs, Real.norm_eq_abs] at k
    have hC0 : 0 ≤ C := by
      have := (abs_nonneg _).trans (b2 x hx)
      by_contra hcon
      nlinarith [p1 x hx]
    have k1 : |y - x| ≤ |x - a| := by
      rcases Set.mem_uIcc.mp hy with ⟨i1, i2⟩ | ⟨i1, i2⟩
      · rw [abs_of_nonpos (by linarith), abs_of_nonneg (by linarith)]; linarith
      · rw [abs_of_nonneg (by linarith), abs_of_nonpos (by linarith)]; linarith
    have k2 : log (h1 y) - log (h1 x) ≤ 0.06 := (le_abs_self _).trans (k.trans ((mul_le_mul_of_nonneg_left (k1.trans hxr) hC0).trans hC))
    rw [← log_div (p1 y hyI).ne' (p1 x hx).ne', log_le_iff_le_exp (div_pos (p1 y hyI) (p1 x hx)), div_le_iff₀ (p1 x hx)] at k2
    have k3 : exp (0.06:ℝ) ≤ 1.07 := by dyadic_interval [prec := 60]
    exact k2.trans (mul_le_mul_of_nonneg_right k3 (p1 x hx).le)
  have k := (convex_uIcc a x).norm_image_sub_le_of_norm_hasDerivWithin_le (f := h) (f' := h1) (C := 1.07 * h1 x)
    (fun z hz => (d0 z ((Set.uIcc_subset_Icc ha' hx) hz)).hasDerivWithinAt) (fun z hz => by
      rw [Real.norm_eq_abs, abs_of_pos (p1 z ((Set.uIcc_subset_Icc ha' hx) hz))]; exact lg z hz) Set.left_mem_uIcc Set.right_mem_uIcc
  rw [ha, sub_zero, Real.norm_eq_abs, Real.norm_eq_abs] at k
  rw [abs_div, abs_of_pos (p1 x hx), div_le_iff₀ (p1 x hx)]
  linarith

/-- Newton's step leaves at most a multiple of the square of the distance. -/
lemma newton_near {x : ℝ} (hx : x ∈ Set.Icc (a - r) (a + r)) : |x - h x / h1 x - a| ≤ 1.07 * C * |x - a| ^ 2 := by
  have hr : 0 ≤ r := by linarith [hx.1, hx.2]
  have ha' : a ∈ Set.Icc (a - r) (a + r) := ⟨by linarith, by linarith⟩
  have hC0 : 0 ≤ C := by
    have := (abs_nonneg _).trans (b2 x hx)
    by_contra hcon
    nlinarith [p1 x hx]
  have k := (convex_uIcc a x).norm_image_sub_le_of_norm_hasDerivWithin_le (f := fun x => x - h x / h1 x) (f' := fun x => h x / h1 x * (h2 x / h1 x)) (C := 1.07 * |x - a| * C)
    (fun z hz => by
      have hzI := (Set.uIcc_subset_Icc ha' hx) hz
      refine (((hasDerivAt_id z).sub ((d0 z hzI).div (d1 z hzI) (p1 z hzI).ne')).congr_deriv ?_).hasDerivWithinAt
      have := (p1 z hzI).ne'
      field_simp; ring) (fun z hz => by
      have hzI := (Set.uIcc_subset_Icc ha' hx) hz
      have k0 := ratio_near d0 d1 ha p1 b2 hC hzI
      have k1 : |z - a| ≤ |x - a| := by
        rcases Set.mem_uIcc.mp hz with ⟨i1, i2⟩ | ⟨i1, i2⟩
        · rw [abs_of_nonneg (by linarith), abs_of_nonneg (by linarith)]; linarith
        · rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)]; linarith
      have k2 : |h2 z / h1 z| ≤ C := by rw [abs_div, abs_of_pos (p1 z hzI), div_le_iff₀ (p1 z hzI)]; exact b2 z hzI
      rw [Real.norm_eq_abs, abs_mul]
      exact mul_le_mul (k0.trans (by linarith)) k2 (abs_nonneg _) (by positivity)) Set.left_mem_uIcc Set.right_mem_uIcc
  rw [ha, zero_div, sub_zero, Real.norm_eq_abs, Real.norm_eq_abs] at k
  refine k.trans (le_of_eq ?_); ring

include d2 b3

/-- Halley's step leaves at most a multiple of the cube of the distance. -/
lemma halley_near {x : ℝ} (hx : x ∈ Set.Icc (a - r) (a + r)) :
    |x - 2 * h x * h1 x / (2 * h1 x ^ 2 - h x * h2 x) - a| ≤ 0.31 * (3 * C ^ 2 + 2 * C3) * |x - a| ^ 3 := by
  have hr : 0 ≤ r := by linarith [hx.1, hx.2]
  have ha' : a ∈ Set.Icc (a - r) (a + r) := ⟨by linarith, by linarith⟩
  have nn : ∀ {c : ℝ} {g : ℝ → ℝ}, |g x| ≤ c * h1 x → 0 ≤ c := fun {c g} hg => by
    have := (abs_nonneg _).trans hg
    by_contra hcon
    nlinarith [p1 x hx]
  have hC0 : 0 ≤ C := nn (b2 x hx)
  have hC30 : 0 ≤ C3 := nn (b3 x hx)
  have facts : ∀ z ∈ Set.uIcc a x, z ∈ Set.Icc (a - r) (a + r) ∧ |h z / h1 z| ≤ 1.07 * |x - a| ∧ |h2 z / h1 z| ≤ C ∧ |h3 z / h1 z| ≤ C3 ∧
      1.935 ≤ 2 - h z / h1 z * (h2 z / h1 z) := by
    intro z hz
    have hzI := (Set.uIcc_subset_Icc ha' hx) hz
    have hzr : |z - a| ≤ r := abs_le.mpr ⟨by linarith [hzI.1], by linarith [hzI.2]⟩
    have k0 := ratio_near d0 d1 ha p1 b2 hC hzI
    have k1 : |z - a| ≤ |x - a| := by
      rcases Set.mem_uIcc.mp hz with ⟨i1, i2⟩ | ⟨i1, i2⟩
      · rw [abs_of_nonneg (by linarith), abs_of_nonneg (by linarith)]; linarith
      · rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)]; linarith
    have k2 : |h2 z / h1 z| ≤ C := by rw [abs_div, abs_of_pos (p1 z hzI), div_le_iff₀ (p1 z hzI)]; exact b2 z hzI
    have k3 : |h3 z / h1 z| ≤ C3 := by rw [abs_div, abs_of_pos (p1 z hzI), div_le_iff₀ (p1 z hzI)]; exact b3 z hzI
    refine ⟨hzI, k0.trans (by linarith), k2, k3, ?_⟩
    have k4 : |h z / h1 z * (h2 z / h1 z)| ≤ 1.07 * r * C := by
      rw [abs_mul]; exact mul_le_mul (k0.trans (by linarith)) k2 (abs_nonneg _) (by positivity)
    have := (le_abs_self _).trans k4
    nlinarith
  have k := (convex_uIcc a x).norm_image_sub_le_of_norm_hasDerivWithin_le (f := fun x => x - 2 * h x * h1 x / (2 * h1 x ^ 2 - h x * h2 x))
    (f' := fun x => (h x / h1 x) ^ 2 * (3 * (h2 x / h1 x) ^ 2 - 2 * (h3 x / h1 x)) / (2 - h x / h1 x * (h2 x / h1 x)) ^ 2)
    (C := 0.31 * (3 * C ^ 2 + 2 * C3) * |x - a| ^ 2)
    (fun z hz => by
      obtain ⟨hzI, -, -, -, k4⟩ := facts z hz
      have hp := (p1 z hzI).ne'
      have e : 2 * h1 z ^ 2 - h z * h2 z = h1 z ^ 2 * (2 - h z / h1 z * (h2 z / h1 z)) := by field_simp
      have hD : 2 * h1 z ^ 2 - h z * h2 z ≠ 0 := by rw [e]; exact mul_ne_zero (pow_ne_zero 2 hp) (by linarith)
      have dD := (((d1 z hzI).pow 2).const_mul 2).sub ((d0 z hzI).mul (d2 z hzI))
      have dN := ((d0 z hzI).const_mul 2).mul (d1 z hzI)
      refine (((hasDerivAt_id z).sub (dN.div dD hD)).congr_deriv ?_).hasDerivWithinAt
      have hD' : 2 - h z / h1 z * (h2 z / h1 z) ≠ 0 := by linarith
      have e2 : 2 - h z / h1 z * (h2 z / h1 z) = (2 * h1 z ^ 2 - h z * h2 z) / h1 z ^ 2 := by field_simp
      simp only [Pi.sub_apply, Pi.mul_apply, Pi.pow_apply]
      rw [e2]
      field_simp
      push_cast; ring) (fun z hz => by
      obtain ⟨hzI, k0, k2, k3, k4⟩ := facts z hz
      generalize h z / h1 z = P at *
      generalize h2 z / h1 z = Q at *
      generalize h3 z / h1 z = T at *
      have q1 : P ^ 2 ≤ (1.07 * |x - a|) ^ 2 := by rw [← sq_abs P]; exact pow_le_pow_left₀ (abs_nonneg _) k0 2
      have q2 : Q ^ 2 ≤ C ^ 2 := by rw [← sq_abs Q]; exact pow_le_pow_left₀ (abs_nonneg _) k2 2
      have q3 : |3 * Q ^ 2 - 2 * T| ≤ 3 * C ^ 2 + 2 * C3 := by
        rw [abs_le] at k3 ⊢; constructor <;> nlinarith [sq_nonneg Q]
      have q4 : 1.935 ^ 2 ≤ (2 - P * Q) ^ 2 := pow_le_pow_left₀ (by norm_num) k4 2
      rw [Real.norm_eq_abs, abs_div, abs_mul, abs_of_nonneg (sq_nonneg P), abs_of_nonneg (sq_nonneg (2 - P * Q)), div_le_iff₀ (by nlinarith)]
      have q5 := mul_le_mul q1 q3 (abs_nonneg _) (by positivity)
      have q6 : 0 ≤ (3 * C ^ 2 + 2 * C3) * |x - a| ^ 2 := by positivity
      nlinarith [mul_le_mul_of_nonneg_left q4 q6]) Set.left_mem_uIcc Set.right_mem_uIcc
  rw [ha, mul_zero, zero_mul, zero_div, sub_zero, Real.norm_eq_abs, Real.norm_eq_abs] at k
  refine k.trans (le_of_eq ?_); ring

end Steps

/-! ## The moments -/

variable {ι : Type*}

/-- The sum of `n u ^ k exp (b u)`. -/
noncomputable def powSum (S : Finset ι) (n u : ι → ℝ) (k : ℕ) (b : ℝ) : ℝ := ∑ i ∈ S, n i * (u i ^ k * exp (b * u i))

/-- The mean of `(b u) ^ k` under the weights `n exp (b u)`. -/
noncomputable def mom (S : Finset ι) (n u : ι → ℝ) (k : ℕ) (b : ℝ) : ℝ := b ^ k * powSum S n u k b / powSum S n u 0 b

/-- The slopes of `log (b U(b))` in the log of the shape, from the moments at `b`: the first, the second, and the third. -/
noncomputable def slope1 (S : Finset ι) (n u : ι → ℝ) (b : ℝ) : ℝ := 1 + mom S n u 2 b / mom S n u 1 b - mom S n u 1 b
noncomputable def slope2 (S : Finset ι) (n u : ι → ℝ) (b : ℝ) : ℝ :=
  mom S n u 2 b / mom S n u 1 b + mom S n u 3 b / mom S n u 1 b - (mom S n u 2 b / mom S n u 1 b) ^ 2 - mom S n u 1 b * slope1 S n u b
noncomputable def slope3 (S : Finset ι) (n u : ι → ℝ) (b : ℝ) : ℝ :=
  (mom S n u 2 b / mom S n u 1 b + mom S n u 3 b / mom S n u 1 b - (mom S n u 2 b / mom S n u 1 b) ^ 2) * (1 - 2 * (mom S n u 2 b / mom S n u 1 b)) +
    (2 * (mom S n u 3 b / mom S n u 1 b) + mom S n u 4 b / mom S n u 1 b - mom S n u 3 b / mom S n u 1 b * (mom S n u 2 b / mom S n u 1 b)) -
    (mom S n u 1 b * slope1 S n u b ^ 2 + mom S n u 1 b * slope2 S n u b)

/-- Newton's factor: `(1 / (b U)) ^ (1 / slope1)`. -/
noncomputable def newtonFactor (S : Finset ι) (n u : ι → ℝ) (b : ℝ) : ℝ := (1 / (b * meanU S n u b)) ^ (1 / slope1 S n u b)

/-- Halley's factor. -/
noncomputable def halleyFactor (S : Finset ι) (n u : ι → ℝ) (b : ℝ) : ℝ :=
  exp (-(2 * log (b * meanU S n u b) * slope1 S n u b / (2 * slope1 S n u b ^ 2 - log (b * meanU S n u b) * slope2 S n u b)))

lemma mom_one (S : Finset ι) (n u : ι → ℝ) (b : ℝ) : mom S n u 1 b = b * meanU S n u b := by
  unfold mom meanU powSum expSum1 expSum; simp only [pow_one, pow_zero, one_mul]; ring

section Moments

variable {S : Finset ι} {n u : ι → ℝ} (hn : ∀ i ∈ S, 0 < n i)

lemma hasDeriv_powSum (k : ℕ) (b : ℝ) : HasDerivAt (powSum S n u k) (powSum S n u (k + 1) b) b :=
  HasDerivAt.fun_sum fun i _ => (((hasDeriv_expTerm (u i) b).const_mul (u i ^ k)).const_mul (n i)).congr_deriv (by rw [pow_succ]; ring)

include hn

lemma powSum0_pos (hS : S.Nonempty) (b : ℝ) : 0 < powSum S n u 0 b :=
  sum_pos (fun i hi => mul_pos (hn i hi) (by rw [pow_zero, one_mul]; exact exp_pos _)) hS

lemma hasDeriv_mom (hS : S.Nonempty) (k : ℕ) (x : ℝ) :
    HasDerivAt (fun x => mom S n u k (exp x)) (k * mom S n u k (exp x) + mom S n u (k + 1) (exp x) - mom S n u k (exp x) * mom S n u 1 (exp x)) x := by
  have E0 := (powSum0_pos (u := u) hn hS (exp x)).ne'
  have dk := HasDerivAt.comp x (hasDeriv_powSum (S := S) (n := n) (u := u) k (exp x)) (hasDerivAt_exp x)
  have d0 := HasDerivAt.comp x (hasDeriv_powSum (S := S) (n := n) (u := u) 0 (exp x)) (hasDerivAt_exp x)
  have db : HasDerivAt (fun x => exp x ^ k) (k * exp x ^ k) x := by
    have e : (fun x : ℝ => exp x ^ k) = fun x => exp (k * x) := funext fun x => (exp_natCast_mul k x).symm
    rw [e, ← exp_natCast_mul]
    exact (((hasDerivAt_id x).const_mul (k:ℝ)).exp).congr_deriv (by simp only [id]; ring)
  refine ((db.mul dk).div d0 E0).congr_deriv ?_
  simp only [Function.comp, mom, Pi.mul_apply, zero_add, pow_succ, pow_zero, one_mul]
  field_simp


/-- `h = log (b U(b))` and its slopes in the log of the shape. -/
lemma hasDeriv_slopes (hS : S.Nonempty) {x : ℝ} (h0 : 0 < mom S n u 1 (exp x)) :
    HasDerivAt (fun x => log (mom S n u 1 (exp x))) (slope1 S n u (exp x)) x ∧ HasDerivAt (fun x => slope1 S n u (exp x)) (slope2 S n u (exp x)) x ∧
      HasDerivAt (fun x => slope2 S n u (exp x)) (slope3 S n u (exp x)) x := by
  have e1 := hasDeriv_mom hn (u := u) hS 1 x
  have e2 := hasDeriv_mom hn (u := u) hS 2 x
  have e3 := hasDeriv_mom hn (u := u) hS 3 x
  have h0' := h0.ne'
  have dy : HasDerivAt (fun x => mom S n u 1 (exp x)) (mom S n u 1 (exp x) * slope1 S n u (exp x)) x := e1.congr_deriv (by
    unfold slope1; push_cast; field_simp)
  have da : HasDerivAt (fun x => mom S n u 2 (exp x) / mom S n u 1 (exp x)) (mom S n u 2 (exp x) / mom S n u 1 (exp x) + mom S n u 3 (exp x) / mom S n u 1 (exp x) -
      (mom S n u 2 (exp x) / mom S n u 1 (exp x)) ^ 2) x := (e2.div e1 h0').congr_deriv (by push_cast; field_simp; ring)
  have dq : HasDerivAt (fun x => mom S n u 3 (exp x) / mom S n u 1 (exp x)) (2 * (mom S n u 3 (exp x) / mom S n u 1 (exp x)) + mom S n u 4 (exp x) / mom S n u 1 (exp x) -
      mom S n u 3 (exp x) / mom S n u 1 (exp x) * (mom S n u 2 (exp x) / mom S n u 1 (exp x))) x := (e3.div e1 h0').congr_deriv (by push_cast; field_simp; ring)
  have d1 : HasDerivAt (fun x => slope1 S n u (exp x)) (slope2 S n u (exp x)) x := (da.const_add 1).sub dy
  refine ⟨(dy.log h0').congr_deriv (by field_simp), d1, ?_⟩
  refine (((da.add dq).sub (da.pow 2)).sub (dy.mul d1)).congr_deriv ?_
  unfold slope3; push_cast; ring

variable {D : Finset ι} (hDS : D ⊆ S) (hD : D.Nonempty) (h0 : ∑ i ∈ D, n i * u i = 0) {j : ι} (hj : j ∈ S) (hmax : ∀ i ∈ S, u i ≤ u j)

include hDS hD h0 hj hmax

/-- What a unit with a `u` below 0 can add to a moment is bounded; the failures keep the sum of the weights from being small. So with `V = b M` and `ν` units to a failure: -/
lemma moment_bounds {b nu : ℝ} (hb : 0 < b) (hnu : nu = (∑ i ∈ S, n i) / ∑ i ∈ D, n i) (hu : 0 < u j) :
    mom S n u 2 b ≤ b * u j * (mom S n u 1 b + 0.37 * nu) + 0.55 * nu ∧ |mom S n u 3 b| ≤ b * u j * mom S n u 2 b + 1.35 * nu ∧
      mom S n u 4 b ≤ (b * u j) ^ 2 * mom S n u 2 b + 4.7 * nu ∧ 0 ≤ mom S n u 4 b ∧ mom S n u 1 b ^ 2 ≤ mom S n u 2 b := by
  have hS : S.Nonempty := ⟨j, hj⟩
  have hr : 0 < ∑ i ∈ D, n i := sum_pos (fun i hi => hn i (hDS hi)) hD
  have E0 := powSum0_pos (u := u) hn hS b
  have hnu0 : 0 ≤ nu := by rw [hnu]; exact div_nonneg (sum_nonneg fun i hi => (hn i hi).le) hr.le
  set V := b * u j with hV
  have hV0 : 0 < V := mul_pos hb hu
  have low : ∑ i ∈ D, n i ≤ powSum S n u 0 b := by
    have k1 : ∑ i ∈ D, n i * (b * u i + 1) ≤ ∑ i ∈ D, n i * exp (b * u i) := sum_le_sum fun i hi =>
      mul_le_mul_of_nonneg_left (add_one_le_exp _) (hn i (hDS hi)).le
    have k2 : ∑ i ∈ D, n i * (b * u i + 1) = b * ∑ i ∈ D, n i * u i + ∑ i ∈ D, n i := by
      rw [mul_sum, ← sum_add_distrib]; exact sum_congr rfl fun i _ => by ring
    rw [k2, h0, mul_zero, zero_add] at k1
    refine (k1.trans (sum_le_sum_of_subset_of_nonneg hDS fun i hi _ => (mul_pos (hn i hi) (exp_pos _)).le)).trans (le_of_eq ?_)
    unfold powSum; simp
  have hN : ∑ i ∈ S, n i ≤ nu * powSum S n u 0 b := by
    have : ∑ i ∈ S, n i = nu * ∑ i ∈ D, n i := by rw [hnu, div_mul_cancel₀ _ hr.ne']
    rw [this]; exact mul_le_mul_of_nonneg_left low hnu0
  have eM : ∀ k, mom S n u k b * powSum S n u 0 b = ∑ i ∈ S, n i * ((b * u i) ^ k * exp (b * u i)) := fun k => by
    unfold mom; rw [div_mul_cancel₀ _ E0.ne']; unfold powSum; rw [mul_sum]; exact sum_congr rfl fun i _ => by rw [mul_pow]; ring
  -- from a bound for each unit to one for the means
  have lift : ∀ (g : ℝ → ℝ) (G c : ℝ), 0 ≤ c → ∑ i ∈ S, n i * (g (b * u i) * exp (b * u i)) = G * powSum S n u 0 b → (∀ v ≤ V, g v * exp v ≤ c) → G ≤ c * nu := by
    intro g G c hc hG hg
    have k1 : ∑ i ∈ S, n i * (g (b * u i) * exp (b * u i)) ≤ ∑ i ∈ S, n i * c := sum_le_sum fun i hi =>
      mul_le_mul_of_nonneg_left (hg _ (mul_le_mul_of_nonneg_left (hmax i hi) hb.le)) (hn i hi).le
    rw [hG, ← sum_mul] at k1
    have k2 := mul_le_mul_of_nonneg_left hN hc
    exact le_of_mul_le_mul_right (by linarith) E0
  have neg : ∀ (k : ℕ) (c : ℝ), 0 < k → (k:ℝ) ^ k * exp (-k) ≤ c → ∀ v ≤ 0, |v| ^ k * exp v ≤ c := by
    intro k c hk hc v hv
    refine le_trans ?_ hc
    have hk0 : (0:ℝ) < k := by exact_mod_cast hk
    have k1 := add_one_le_exp (|v| / k - 1)
    have k2 := pow_le_pow_left₀ (div_nonneg (abs_nonneg v) hk0.le) (show |v| / k ≤ exp (|v| / k - 1) by linarith) k
    rw [← exp_natCast_mul, div_pow, div_le_iff₀ (by positivity)] at k2
    have k3 := mul_le_mul_of_nonneg_right k2 (exp_pos v).le
    refine k3.trans (le_of_eq ?_)
    have e : (k:ℝ) * (|v| / k - 1) + v = -k := by rw [abs_of_nonpos hv]; field_simp; ring
    rw [mul_right_comm, ← exp_add, e]; ring
  have n1 := neg 1 0.37 one_pos (by norm_num; dyadic_interval [prec := 60])
  have n2 := neg 2 0.55 two_pos (by norm_num; dyadic_interval [prec := 60])
  have n3 := neg 3 1.35 (by norm_num) (by norm_num; dyadic_interval [prec := 60])
  have n4 := neg 4 4.7 (by norm_num) (by norm_num; dyadic_interval [prec := 60])
  simp only [pow_one] at n1
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · have := lift (fun v => v ^ 2 - V * v) (mom S n u 2 b - V * mom S n u 1 b) (V * 0.37 + 0.55) (by positivity) (by
      rw [sub_mul, mul_assoc V, eM, eM, mul_sum, ← sum_sub_distrib]; exact sum_congr rfl fun i _ => by ring) (fun v hv => by
      have hp := exp_pos v
      rcases le_total 0 v with h | h
      · have : v ^ 2 - V * v ≤ 0 := by nlinarith
        have := mul_nonpos_of_nonpos_of_nonneg this hp.le
        have : 0 < V * 0.37 + 0.55 := by positivity
        linarith
      · have a1 := mul_le_mul_of_nonneg_left (n1 v h) hV0.le
        have a2 := n2 v h
        rw [sq_abs] at a2
        rw [abs_of_nonpos h] at a1
        linarith)
    linarith
  · have up := lift (fun v => v ^ 3 - V * v ^ 2) (mom S n u 3 b - V * mom S n u 2 b) 1.35 (by norm_num) (by
      rw [sub_mul, mul_assoc V, eM, eM, mul_sum, ← sum_sub_distrib]; exact sum_congr rfl fun i _ => by ring) (fun v hv => by
      have : v ^ 3 - V * v ^ 2 ≤ 0 := by nlinarith [mul_nonneg (sq_nonneg v) (sub_nonneg.mpr hv)]
      have := mul_nonpos_of_nonpos_of_nonneg this (exp_pos v).le
      linarith)
    have down := lift (fun v => -v ^ 3 - V * v ^ 2) (-mom S n u 3 b - V * mom S n u 2 b) 1.35 (by norm_num) (by
      rw [sub_mul, neg_mul, mul_assoc V, eM, eM, mul_sum, ← sum_neg_distrib, ← sum_sub_distrib]; exact sum_congr rfl fun i _ => by ring) (fun v hv => by
      have hp := exp_pos v
      have q : 0 ≤ V * v ^ 2 * exp v := by positivity
      rcases le_total 0 v with h | h
      · have : 0 ≤ v ^ 3 * exp v := by positivity
        linarith
      · have a := n3 v h
        have e : |v| ^ 3 = -v ^ 3 := by rw [abs_of_nonpos h]; ring
        rw [e] at a
        linarith)
    rw [abs_le]; constructor <;> linarith
  · have := lift (fun v => v ^ 4 - V ^ 2 * v ^ 2) (mom S n u 4 b - V ^ 2 * mom S n u 2 b) 4.7 (by norm_num) (by
      rw [sub_mul, mul_assoc (V ^ 2), eM, eM, mul_sum, ← sum_sub_distrib]; exact sum_congr rfl fun i _ => by ring) (fun v hv => by
      have hp := exp_pos v
      rcases le_total 0 v with h | h
      · have k1 := pow_le_pow_left₀ h hv 2
        have : v ^ 4 - V ^ 2 * v ^ 2 ≤ 0 := by nlinarith [mul_nonneg (sq_nonneg v) (sub_nonneg.mpr k1)]
        have := mul_nonpos_of_nonpos_of_nonneg this hp.le
        linarith
      · have a := n4 v h
        have e : |v| ^ 4 = v ^ 4 := by rw [abs_of_nonpos h]; ring
        rw [e] at a
        have : 0 ≤ V ^ 2 * v ^ 2 * exp v := by positivity
        linarith)
    linarith
  · have k : 0 ≤ mom S n u 4 b * powSum S n u 0 b := by
      rw [eM]; exact sum_nonneg fun i hi => mul_nonneg (hn i hi).le (mul_nonneg (by positivity) (exp_pos _).le)
    exact nonneg_of_mul_nonneg_left k E0
  · have k := sum_sq_le_sum_mul_sum_of_sq_le_mul S (r := fun i => n i * ((b * u i) ^ 1 * exp (b * u i))) (f := fun i => n i * ((b * u i) ^ 0 * exp (b * u i)))
      (g := fun i => n i * ((b * u i) ^ 2 * exp (b * u i))) (fun i hi => mul_nonneg (hn i hi).le (by positivity))
      (fun i hi => mul_nonneg (hn i hi).le (by positivity)) fun i _ => le_of_eq (by ring)
    rw [← eM, ← eM, ← eM] at k
    have one : mom S n u 0 b = 1 := by unfold mom; rw [pow_zero, one_mul, div_self E0.ne']
    rw [one] at k
    have p := pow_pos E0 2
    exact le_of_mul_le_mul_right (by linarith) p

end Moments

lemma third_number {R y a q z a' h1 : ℝ} (hR : 1 ≤ R) (y1 : 0.98 ≤ y) (y2 : y ≤ 1.02) (ha1 : 0.98 ≤ a) (s1 : a ≤ 1.96 * R) (s2 : |q| ≤ 2.46 * (a * R))
    (hz0 : 0 ≤ z) (s3 : z ≤ 6 * (a * R ^ 2)) (s4 : |a'| ≤ 5.45 * (a * R)) (s5 : |a' - y * h1| ≤ 6.65 * (h1 * R)) (g1 : 1 ≤ h1) (g2 : a ≤ 1.02 * h1)
    (g3 : h1 ≤ 1.98 * R) : |a' * (1 - 2 * a) + (2 * q + z - q * a) - (y * h1 ^ 2 + y * (a' - y * h1))| ≤ 55 * R ^ 2 * h1 := by
  have hR0 : 0 < R := by linarith
  have hy0 : 0 < y := by linarith
  have ha0 : 0 < a := by linarith
  have hh0 : 0 < h1 := by linarith
  have aR : 0 < a * R := mul_pos ha0 hR0
  have aRR : a * R ≤ a * R ^ 2 := by
    have := mul_le_mul_of_nonneg_left hR aR.le
    linarith [show a * R * R = a * R ^ 2 by ring]
  have t1 : |a' * (1 - 2 * a)| ≤ 27 * (a * R ^ 2) := by
    rw [abs_mul]
    have k : |1 - 2 * a| ≤ 4.93 * R := by rw [abs_le]; constructor <;> linarith
    have := mul_le_mul s4 k (abs_nonneg _) (by positivity)
    have e : 5.45 * (a * R) * (4.93 * R) = 5.45 * 4.93 * (a * R ^ 2) := by ring
    have : 0 < a * R ^ 2 := by positivity
    linarith
  have t2 : |2 * q + z - q * a| ≤ 15.9 * (a * R ^ 2) := by
    have k : |q * a| ≤ 4.83 * (a * R ^ 2) := by
      rw [abs_mul, abs_of_pos ha0]
      have := mul_le_mul s2 s1 ha0.le (by positivity)
      have e : 2.46 * (a * R) * (1.96 * R) = 2.46 * 1.96 * (a * R ^ 2) := by ring
      have : 0 < a * R ^ 2 := by positivity
      linarith
    rw [abs_le] at k s2 ⊢; constructor <;> linarith
  have hR1 : 0 < h1 * R := mul_pos hh0 hR0
  have hRR : h1 * R ≤ h1 * R ^ 2 := by
    have := mul_le_mul_of_nonneg_left hR hR1.le
    linarith [show h1 * R * R = h1 * R ^ 2 by ring]
  have t3 : |y * h1 ^ 2 + y * (a' - y * h1)| ≤ 8.9 * (h1 * R ^ 2) := by
    have k1 : 0 ≤ y * h1 ^ 2 := by positivity
    have k2 : y * h1 ^ 2 ≤ 1.02 * (1.98 * (h1 * R)) := by
      have : h1 ^ 2 ≤ 1.98 * (h1 * R) := by
        have := mul_le_mul_of_nonneg_left g3 hh0.le
        linarith [show h1 * h1 = h1 ^ 2 by ring]
      exact mul_le_mul y2 this (sq_nonneg _) (by norm_num)
    have k3 : |y * (a' - y * h1)| ≤ 1.02 * (6.65 * (h1 * R)) := by
      rw [abs_mul, abs_of_pos hy0]; exact mul_le_mul y2 s5 (abs_nonneg _) (by norm_num)
    rw [abs_le] at k3 ⊢; constructor <;> linarith
  have g6 : a * R ^ 2 ≤ 1.02 * (h1 * R ^ 2) := by
    have := mul_le_mul_of_nonneg_right g2 (sq_nonneg R)
    linarith
  have fin : 0 < h1 * R ^ 2 := by positivity
  have e : 55 * R ^ 2 * h1 = 55 * (h1 * R ^ 2) := by ring
  rw [e]
  rw [abs_le] at t1 t2 t3 ⊢; constructor <;> linarith

/-- the bounds of the slopes from those of the moments, in numbers: `y`, `a`, `q`, `z` are the first moment, and the second, third and fourth over it -/
lemma slopes_numbers {V nu R y a q z : ℝ} (hnu : 1 ≤ nu) (hV : 0.99 ≤ V) (hR : 1 ≤ R) (hVR : V ≤ 1.01 * R) (hnR : nu ≤ R) (hVnu : V * nu ≤ 1.01 * R)
    (y1 : 0.98 ≤ y) (y2 : y ≤ 1.02) (ha0 : y ≤ a) (ha : a * y ≤ V * (y + 0.37 * nu) + 0.55 * nu) (hq : |q * y| ≤ V * (a * y) + 1.35 * nu)
    (hz0 : 0 ≤ z) (hz : z * y ≤ V ^ 2 * (a * y) + 4.7 * nu) :
    0 < 1 + a - y ∧ |a + q - a ^ 2 - y * (1 + a - y)| ≤ 6.7 * R * (1 + a - y) ∧
      |(a + q - a ^ 2) * (1 - 2 * a) + (2 * q + z - q * a) - (y * (1 + a - y) ^ 2 + y * (a + q - a ^ 2 - y * (1 + a - y)))| ≤ 55 * R ^ 2 * (1 + a - y) := by
  have hy0 : 0 < y := by linarith
  have ha1 : 0.98 ≤ a := by linarith
  have hR0 : 0 < R := by linarith
  have hV0 : 0 < V := by linarith
  -- `a` is at most a multiple of `R`
  have s1 : a ≤ 1.96 * R := by
    have k : 0.98 * a ≤ a * y := by nlinarith
    have k2 : V * y ≤ 1.02 * (1.01 * R) := by nlinarith
    nlinarith
  have aR : 0 ≤ a * R := by positivity
  have aR' : a ≤ a * R := by nlinarith
  have oneR : 0.98 * R ≤ a * R := by nlinarith
  have s2 : |q| ≤ 2.46 * (a * R) := by
    rw [abs_mul, abs_of_pos hy0] at hq
    have k : 0.98 * |q| ≤ |q| * y := by nlinarith [abs_nonneg q]
    have k2 : V * (a * y) ≤ 1.02 * 1.01 * (a * R) := by
      have := mul_le_mul_of_nonneg_left hVR (show 0 ≤ a * y by positivity)
      have k3 := mul_le_mul_of_nonneg_left y2 aR
      nlinarith
    nlinarith
  have s3 : z ≤ 6 * (a * R ^ 2) := by
    have k : 0.98 * z ≤ z * y := by nlinarith
    have k0 : V ^ 2 ≤ 1.0201 * R ^ 2 := by nlinarith
    have k2 : V ^ 2 * (a * y) ≤ 1.0201 * 1.02 * (a * R ^ 2) := by
      have k3 := mul_le_mul k0 y2 hy0.le (by positivity)
      have := mul_le_mul_of_nonneg_left k3 (show 0 ≤ a by linarith)
      nlinarith
    have k4 : 0.98 * R ≤ a * R ^ 2 := by nlinarith
    nlinarith
  set h1 := 1 + a - y with hh1
  have g1 : 1 ≤ h1 := by linarith
  have g2 : a ≤ 1.02 * h1 := by linarith
  have g3 : h1 ≤ 1.98 * R := by linarith
  have g4 : a * R ≤ 1.02 * (h1 * R) := by nlinarith
  have hR1 : 0 ≤ h1 * R := by positivity
  have g5 : h1 ≤ h1 * R := by nlinarith
  have sq1 : a ^ 2 ≤ 1.96 * (a * R) := by nlinarith
  set a' := a + q - a ^ 2 with ha'
  have s4 : |a'| ≤ 5.45 * (a * R) := by
    rw [abs_le] at s2 ⊢; constructor <;> nlinarith [sq_nonneg a]
  have s5 : |a' - y * h1| ≤ 6.65 * (h1 * R) := by
    have k : 0 ≤ y * h1 := by positivity
    have k2 : y * h1 ≤ 1.02 * h1 := by nlinarith
    rw [abs_le] at s4 ⊢; constructor <;> linarith
  refine ⟨by linarith, s5.trans (by linarith [mul_comm h1 R]), ?_⟩
  exact third_number hR y1 y2 ha1 s1 s2 hz0 s3 s4 s5 g1 g2 g3

section Near

variable {ι : Type*} {S D : Finset ι} {n u : ι → ℝ} (hn : ∀ i ∈ S, 0 < n i) (hDS : D ⊆ S) (hD : D.Nonempty) (h0 : ∑ i ∈ D, n i * u i = 0) {j : ι} (hj : j ∈ S)
  (hmax : ∀ i ∈ S, u i ≤ u j) (hu : 0 < u j) {bs : ℝ} (hbs : 0 < bs) (hroot : shapeP S n u bs = 0) {nu R : ℝ} (hnu : nu = (∑ i ∈ S, n i) / ∑ i ∈ D, n i)
  (hR : R = nu * (bs * u j))

include hn hDS hD hj hmax hu hbs hroot hnu hR

omit hD in
lemma R_ge (hD : D.Nonempty) : 1 ≤ nu ∧ 1 ≤ bs * u j ∧ 1 ≤ R := by
  have hr : 0 < ∑ i ∈ D, n i := sum_pos (fun i hi => hn i (hDS hi)) hD
  have k1 : 1 ≤ nu := by rw [hnu, one_le_div hr]; exact sum_le_sum_of_subset_of_nonneg hDS fun i hi _ => (hn i hi).le
  have k2 : 1 ≤ bs * u j := (div_le_iff₀ hu).mp (running_bounds hn ⟨j, hj, hu⟩ hbs hroot hj hmax).1
  exact ⟨k1, k2, by rw [hR]; nlinarith⟩

include h0

/-- **Near the best shape** the first moment is near 1, and the slopes are bounded by multiples of `R`. -/
lemma near_moments {x : ℝ} (hx : x ∈ Set.Icc (log bs - 1 / (120 * R)) (log bs + 1 / (120 * R))) :
    0.98 ≤ mom S n u 1 (exp x) ∧ mom S n u 1 (exp x) ≤ 1.02 ∧ 0 < slope1 S n u (exp x) ∧ |slope2 S n u (exp x)| ≤ 6.7 * R * slope1 S n u (exp x) ∧
      |slope3 S n u (exp x)| ≤ 55 * R ^ 2 * slope1 S n u (exp x) := by
  have hS : S.Nonempty := ⟨j, hj⟩
  have hM : ∃ i ∈ S, 0 < u i := ⟨j, hj, hu⟩
  obtain ⟨n1, v1, R1⟩ := R_ge hn hDS hj hmax hu hbs hroot hnu hR hD
  have hR0 : 0 < R := by linarith
  have rr : 1 / (120 * R) * R = 1 / 120 := by field_simp
  have r0 : 0 < 1 / (120 * R) := by positivity
  have r1 : 1 / (120 * R) ≤ 1 / 120 := by nlinarith
  have hsV : bs * u j ≤ R := by rw [hR]; nlinarith
  have hnR : nu ≤ R := by rw [hR]; nlinarith
  -- `V` near the best shape
  have up : ∀ z, z ≤ log bs + 1 / (120 * R) → exp z * u j ≤ 1.01 * (bs * u j) := by
    intro z hz
    have k1 : exp z ≤ bs * exp (1 / 120) := by
      calc exp z ≤ exp (log bs + 1 / 120) := exp_le_exp.mpr (by linarith)
        _ = _ := by rw [exp_add, exp_log hbs]
    have k2 : exp (1 / 120 : ℝ) ≤ 1.01 := by dyadic_interval [prec := 60]
    have k3 := mul_le_mul_of_nonneg_left k2 hbs.le
    nlinarith
  have dY := fun z => hasDeriv_mom hn (u := u) hS 1 z
  have at1 : mom S n u 1 (exp (log bs)) = 1 := by rw [exp_log hbs, mom_one, meanU_root hn hM hbs hroot]; field_simp
  -- the slope of the first moment, from the moment itself
  have sl : ∀ z y0, z ≤ log bs + 1 / (120 * R) → mom S n u 1 (exp z) ≤ y0 → 0 ≤ y0 →
      ((1:ℕ):ℝ) * mom S n u 1 (exp z) + mom S n u (1 + 1) (exp z) - mom S n u 1 (exp z) * mom S n u 1 (exp z) ≤ (0.25 + 1.01 * y0 + 0.93) * R := by
    intro z y0 hz hy hy0
    obtain ⟨b1, -⟩ := moment_bounds hn hDS hD h0 hj hmax (exp_pos z) hnu hu
    have V0 : 0 < exp z * u j := mul_pos (exp_pos z) hu
    have V1 := up z hz
    have V2 : exp z * u j * nu ≤ 1.01 * R := by
      calc _ ≤ 1.01 * (bs * u j) * nu := mul_le_mul_of_nonneg_right V1 (by linarith)
        _ = _ := by rw [hR]; ring
    have V3 : exp z * u j * mom S n u 1 (exp z) ≤ 1.01 * R * y0 :=
      (mul_le_mul_of_nonneg_left hy V0.le).trans (mul_le_mul_of_nonneg_right (V1.trans (by linarith)) hy0)
    push_cast
    nlinarith [sq_nonneg (mom S n u 1 (exp z) - 1 / 2)]
  have hU := meanU_root hn hM hbs hroot
  have near : 0.98 ≤ mom S n u 1 (exp x) ∧ mom S n u 1 (exp x) ≤ 1.02 := by
    rcases lt_trichotomy x (log bs) with hlt | rfl | hlt
    · have below : ∀ z, z ≤ log bs → mom S n u 1 (exp z) ≤ 1 := fun z hz => by
        have hzb : exp z ≤ bs := by rw [← exp_log hbs]; exact exp_le_exp.mpr hz
        rw [mom_one]
        have := mul_le_mul_of_nonneg_left (meanU_mono hn (u := u) hS hzb) (exp_pos z).le
        rw [hU] at this
        refine this.trans ?_
        rw [mul_one_div]; exact (div_le_one hbs).mpr hzb
      refine ⟨?_, (below x hlt.le).trans (by norm_num)⟩
      obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope (fun z => mom S n u 1 (exp z)) _ hlt (fun z _ => (dY z).continuousAt.continuousWithinAt) fun z _ => dY z
      have k := sl c 1 (by linarith [hc.2]) (below c hc.2.le) zero_le_one
      rw [e, at1, div_le_iff₀ (sub_pos.mpr hlt)] at k
      have : log bs - x ≤ 1 / (120 * R) := by linarith [hx.1]
      nlinarith
    · rw [at1]; norm_num
    · have hpos : ∀ z, log bs ≤ z → 1 / bs ≤ meanU S n u (exp z) := fun z hz => by
        rw [← hU]; exact meanU_mono hn hS (by rw [← exp_log hbs]; exact exp_le_exp.mpr hz)
      have b0 : 0 < 1 / bs := one_div_pos.mpr hbs
      have below : ∀ z, log bs ≤ z → z ≤ x → mom S n u 1 (exp z) ≤ mom S n u 1 (exp x) := fun z hz hz' => by
        rw [mom_one, mom_one]
        exact mul_le_mul (exp_le_exp.mpr hz') (meanU_mono hn hS (exp_le_exp.mpr hz')) (b0.le.trans (hpos z hz)) (exp_pos x).le
      have one := below (log bs) le_rfl hlt.le
      rw [at1] at one
      refine ⟨by linarith, ?_⟩
      obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope (fun z => mom S n u 1 (exp z)) _ hlt (fun z _ => (dY z).continuousAt.continuousWithinAt) fun z _ => dY z
      have k := sl c _ (by linarith [hc.2, hx.2]) (below c hc.1.le hc.2.le) (by linarith)
      rw [e, at1, div_le_iff₀ (sub_pos.mpr hlt)] at k
      have k2 : x - log bs ≤ 1 / (120 * R) := by linarith [hx.2]
      have k3 := mul_le_mul_of_nonneg_left k2 (show 0 ≤ (0.25 + 1.01 * mom S n u 1 (exp x) + 0.93) * R by positivity)
      have k4 : (0.25 + 1.01 * mom S n u 1 (exp x) + 0.93) * R * (1 / (120 * R)) = (0.25 + 1.01 * mom S n u 1 (exp x) + 0.93) * (1 / 120) := by field_simp
      rw [k4] at k3
      linarith
  refine ⟨near.1, near.2, ?_⟩
  obtain ⟨b1, b2, b3, b4, b5⟩ := moment_bounds hn hDS hD h0 hj hmax (exp_pos x) hnu hu
  have V1 := up x hx.2
  have V0 : 0.99 ≤ exp x * u j := by
    have k1 : bs * exp (-(1 / 120)) ≤ exp x := by
      calc _ = exp (log bs + -(1 / 120)) := by rw [exp_add, exp_log hbs]
        _ ≤ _ := exp_le_exp.mpr (by linarith [hx.1])
    have k2 : 0.99 ≤ exp (-(1 / 120) : ℝ) := by dyadic_interval [prec := 60]
    have k3 := mul_le_mul_of_nonneg_left k2 hbs.le
    nlinarith
  have V2 : exp x * u j * nu ≤ 1.01 * R := by
    calc _ ≤ 1.01 * (bs * u j) * nu := mul_le_mul_of_nonneg_right V1 (by linarith)
      _ = _ := by rw [hR]; ring
  have y0 : 0 < mom S n u 1 (exp x) := by linarith [near.1]
  have k := slopes_numbers (V := exp x * u j) (nu := nu) (R := R) (y := mom S n u 1 (exp x)) (a := mom S n u 2 (exp x) / mom S n u 1 (exp x))
    (q := mom S n u 3 (exp x) / mom S n u 1 (exp x)) (z := mom S n u 4 (exp x) / mom S n u 1 (exp x)) n1 V0 R1 (V1.trans (by linarith)) hnR V2 near.1 near.2
    (by rw [le_div_iff₀ y0, ← sq]; exact b5) (by rw [div_mul_cancel₀ _ y0.ne']; exact b1)
    (by rw [div_mul_cancel₀ _ y0.ne', div_mul_cancel₀ _ y0.ne']; exact b2) (div_nonneg b4 y0.le)
    (by rw [div_mul_cancel₀ _ y0.ne', div_mul_cancel₀ _ y0.ne']; exact b3)
  exact k

/-- **One factor.** From a shape that is off by at most `1 / (120 R)` on the log scale: Newton's factor leaves at most `7.2 R` times the square of that, and Halley's `76 R ^ 2` times its cube. -/
theorem factors_near {b : ℝ} (hb : 0 < b) (hnear : |log b - log bs| ≤ 1 / (120 * R)) :
    (0 < b * newtonFactor S n u b ∧ |log (b * newtonFactor S n u b) - log bs| ≤ 7.2 * R * |log b - log bs| ^ 2) ∧
      0 < b * halleyFactor S n u b ∧ |log (b * halleyFactor S n u b) - log bs| ≤ 76 * R ^ 2 * |log b - log bs| ^ 3 := by
  have hS : S.Nonempty := ⟨j, hj⟩
  have hM : ∃ i ∈ S, 0 < u i := ⟨j, hj, hu⟩
  obtain ⟨-, -, R1⟩ := R_ge hn hDS hj hmax hu hbs hroot hnu hR hD
  have hR0 : 0 < R := by linarith
  have near := fun x hx => near_moments hn hDS hD h0 hj hmax hu hbs hroot hnu hR (x := x) hx
  have pos : ∀ x ∈ Set.Icc (log bs - 1 / (120 * R)) (log bs + 1 / (120 * R)), 0 < mom S n u 1 (exp x) := fun x hx => by linarith [(near x hx).1]
  have at0 : log (mom S n u 1 (exp (log bs))) = 0 := by
    rw [exp_log hbs, mom_one, meanU_root hn hM hbs hroot, mul_one_div, div_self hbs.ne', log_one]
  have hC : 6.7 * R * (1 / (120 * R)) ≤ 0.06 := by
    have : 6.7 * R * (1 / (120 * R)) = 6.7 / 120 := by field_simp
    rw [this]; norm_num
  have hx : log b ∈ Set.Icc (log bs - 1 / (120 * R)) (log bs + 1 / (120 * R)) := by
    rw [abs_le] at hnear; constructor <;> linarith
  have N := newton_near (h := fun x => log (mom S n u 1 (exp x))) (h1 := fun x => slope1 S n u (exp x)) (h2 := fun x => slope2 S n u (exp x))
    (fun x hx => (hasDeriv_slopes hn hS (pos x hx)).1) (fun x hx => (hasDeriv_slopes hn hS (pos x hx)).2.1) at0 (fun x hx => (near x hx).2.2.1)
    (fun x hx => (near x hx).2.2.2.1) hC hx
  have H := halley_near (h := fun x => log (mom S n u 1 (exp x))) (h1 := fun x => slope1 S n u (exp x)) (h2 := fun x => slope2 S n u (exp x))
    (h3 := fun x => slope3 S n u (exp x)) (fun x hx => (hasDeriv_slopes hn hS (pos x hx)).1) (fun x hx => (hasDeriv_slopes hn hS (pos x hx)).2.1)
    (fun x hx => (hasDeriv_slopes hn hS (pos x hx)).2.2) at0 (fun x hx => (near x hx).2.2.1) (fun x hx => (near x hx).2.2.2.1) (fun x hx => (near x hx).2.2.2.2) hC hx
  have p1 := pos _ hx
  simp only [exp_log hb] at N H p1
  have fN : 0 < newtonFactor S n u b := rpow_pos_of_pos (one_div_pos.mpr (by rw [← mom_one]; exact p1)) _
  have fH : 0 < halleyFactor S n u b := exp_pos _
  have eN : log (b * newtonFactor S n u b) = log b - log (mom S n u 1 b) / slope1 S n u b := by
    rw [log_mul hb.ne' fN.ne']; unfold newtonFactor
    rw [← mom_one, log_rpow (one_div_pos.mpr p1), one_div (mom S n u 1 b), log_inv]; ring
  have eH : log (b * halleyFactor S n u b) = log b - 2 * log (mom S n u 1 b) * slope1 S n u b / (2 * slope1 S n u b ^ 2 - log (mom S n u 1 b) * slope2 S n u b) := by
    rw [log_mul hb.ne' fH.ne']; unfold halleyFactor
    rw [← mom_one, log_exp]; ring
  refine ⟨⟨mul_pos hb fN, ?_⟩, mul_pos hb fH, ?_⟩
  · rw [eN]; refine N.trans ?_
    nlinarith [mul_nonneg hR0.le (sq_nonneg |log b - log bs|)]
  · rw [eH]; refine H.trans ?_
    have : 0 ≤ R ^ 2 * |log b - log bs| ^ 3 := by positivity
    nlinarith

omit hn hDS hD h0 hj hmax hu hroot hnu hR in
/-- If a step halves the distance on the log scale from any shape near enough, the steps go to the best shape. -/
lemma halved_converges {T : ℝ → ℝ} {d : ℝ} (hT : ∀ b, 0 < b → |log b - log bs| ≤ d → 0 < T b ∧ |log (T b) - log bs| ≤ |log b - log bs| / 2) {b : ℝ} (hb : 0 < b)
    (hd : |log b - log bs| ≤ d) : (∀ k, 0 < T^[k] b ∧ |log (T^[k] b) - log bs| ≤ d) ∧ Tendsto (fun k => T^[k] b) atTop (𝓝 bs) := by
  have all : ∀ k, 0 < T^[k] b ∧ |log (T^[k] b) - log bs| ≤ |log b - log bs| * (1 / 2) ^ k := fun k => by
    induction k with
    | zero => simpa using hb
    | succ k ih =>
      have small : |log (T^[k] b) - log bs| ≤ d := ih.2.trans ((mul_le_of_le_one_right (abs_nonneg _) (pow_le_one₀ (by norm_num) (by norm_num))).trans hd)
      obtain ⟨k1, k2⟩ := hT _ ih.1 small
      rw [Function.iterate_succ_apply']
      refine ⟨k1, k2.trans ?_⟩
      rw [pow_succ]; linarith [ih.2]
  refine ⟨fun k => ⟨(all k).1, (all k).2.trans ((mul_le_of_le_one_right (abs_nonneg _) (pow_le_one₀ (by norm_num) (by norm_num))).trans hd)⟩, ?_⟩
  have lg : Tendsto (fun k => log (T^[k] b)) atTop (𝓝 (log bs)) := by
    rw [tendsto_iff_dist_tendsto_zero]
    refine squeeze_zero (fun _ => dist_nonneg) (fun k => (Real.dist_eq _ _).le.trans (all k).2) ?_
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one (show (0:ℝ) ≤ 1 / 2 by norm_num) (by norm_num)).const_mul (|log b - log bs|)
  have := (continuous_exp.tendsto _).comp lg
  rw [exp_log hbs] at this
  exact this.congr fun k => exp_log (all k).1

/-- **Theorem 6.** From a shape that is off by at most `1 / (120 R)` on the log scale both products go to the best shape. This is how far off the log of the shape is at most after one, two, three and four factors.
(`R` is at least 1, so the numbers are below those of the page.) -/
theorem products_converge {b : ℝ} (hb : 0 < b) (hnear : |log b - log bs| ≤ 1 / (120 * R)) :
    (Tendsto (fun k => (fun b => b * newtonFactor S n u b)^[k] b) atTop (𝓝 bs) ∧
      |log ((fun b => b * newtonFactor S n u b)^[1] b) - log bs| ≤ 5.1e-4 / R ∧ |log ((fun b => b * newtonFactor S n u b)^[2] b) - log bs| ≤ 1.9e-6 / R ∧
      |log ((fun b => b * newtonFactor S n u b)^[3] b) - log bs| ≤ 2.7e-11 / R ∧ |log ((fun b => b * newtonFactor S n u b)^[4] b) - log bs| ≤ 5.3e-21 / R) ∧
    Tendsto (fun k => (fun b => b * halleyFactor S n u b)^[k] b) atTop (𝓝 bs) ∧
      |log ((fun b => b * halleyFactor S n u b)^[1] b) - log bs| ≤ 4.5e-5 / R ∧ |log ((fun b => b * halleyFactor S n u b)^[2] b) - log bs| ≤ 7e-12 / R ∧
      |log ((fun b => b * halleyFactor S n u b)^[3] b) - log bs| ≤ 2.7e-32 / R ∧ |log ((fun b => b * halleyFactor S n u b)^[4] b) - log bs| ≤ 1.5e-93 / R := by
  obtain ⟨-, -, R1⟩ := R_ge hn hDS hj hmax hu hbs hroot hnu hR hD
  have hR0 : 0 < R := by linarith
  have one := fun b hb hnear => factors_near hn hDS hD h0 hj hmax hu hbs hroot hnu hR (b := b) hb hnear
  have small : ∀ d : ℝ, 0 ≤ d → d ≤ 1 / (120 * R) → R * d ≤ 1 / 120 := fun d _ hd => by
    have := mul_le_mul_of_nonneg_left hd hR0.le
    have e : R * (1 / (120 * R)) = 1 / 120 := by field_simp
    linarith
  -- one step after another, by the numbers
  have numN : ∀ (d c c' : ℝ), 0 ≤ d → d ≤ c / R → 7.2 * c ^ 2 ≤ c' → 7.2 * R * d ^ 2 ≤ c' / R := fun d c c' h0 h1 h2 => by
    have k := pow_le_pow_left₀ h0 h1 2
    have k2 := mul_le_mul_of_nonneg_left k (show 0 ≤ 7.2 * R by positivity)
    refine k2.trans ?_
    rw [show 7.2 * R * (c / R) ^ 2 = 7.2 * c ^ 2 / R by field_simp]
    exact div_le_div_of_nonneg_right h2 hR0.le
  have numH : ∀ (d c c' : ℝ), 0 ≤ d → d ≤ c / R → 76 * c ^ 3 ≤ c' → 76 * R ^ 2 * d ^ 3 ≤ c' / R := fun d c c' h0 h1 h2 => by
    have k := pow_le_pow_left₀ h0 h1 3
    have k2 := mul_le_mul_of_nonneg_left k (show 0 ≤ 76 * R ^ 2 by positivity)
    refine k2.trans ?_
    rw [show 76 * R ^ 2 * (c / R) ^ 3 = 76 * c ^ 3 / R by field_simp]
    exact div_le_div_of_nonneg_right h2 hR0.le
  have start : |log b - log bs| ≤ (1 / 120) / R := hnear.trans (le_of_eq (by field_simp))
  constructor
  · have H := halved_converges hbs (T := fun b => b * newtonFactor S n u b) (d := 1 / (120 * R)) (fun b hb hnear => by
      obtain ⟨⟨k1, k2⟩, -⟩ := one b hb hnear
      refine ⟨k1, k2.trans ?_⟩
      have := small _ (abs_nonneg _) hnear
      nlinarith [mul_le_mul_of_nonneg_right this (abs_nonneg (log b - log bs)), abs_nonneg (log b - log bs)]) hb hnear
    have st : ∀ k (c c' : ℝ), |log ((fun b => b * newtonFactor S n u b)^[k] b) - log bs| ≤ c / R → 7.2 * c ^ 2 ≤ c' →
        |log ((fun b => b * newtonFactor S n u b)^[k + 1] b) - log bs| ≤ c' / R := fun k c c' h1 h2 => by
      rw [Function.iterate_succ_apply']
      exact ((one _ (H.1 k).1 (H.1 k).2).1.2).trans (numN _ c c' (abs_nonneg _) h1 h2)
    have s1 := st 0 (1 / 120) 5.1e-4 start (by norm_num)
    have s2 := st 1 5.1e-4 1.9e-6 s1 (by norm_num)
    have s3 := st 2 1.9e-6 2.7e-11 s2 (by norm_num)
    exact ⟨H.2, s1, s2, s3, st 3 2.7e-11 5.3e-21 s3 (by norm_num)⟩
  · have H := halved_converges hbs (T := fun b => b * halleyFactor S n u b) (d := 1 / (120 * R)) (fun b hb hnear => by
      obtain ⟨-, k1, k2⟩ := one b hb hnear
      refine ⟨k1, k2.trans ?_⟩
      have k3 := small _ (abs_nonneg _) hnear
      have d0 := abs_nonneg (log b - log bs)
      have k4 := pow_le_pow_left₀ (mul_nonneg hR0.le d0) k3 2
      have := mul_le_mul_of_nonneg_right k4 d0
      calc _ = 76 * ((R * |log b - log bs|) ^ 2 * |log b - log bs|) := by ring
        _ ≤ _ := by linarith) hb hnear
    have st : ∀ k (c c' : ℝ), |log ((fun b => b * halleyFactor S n u b)^[k] b) - log bs| ≤ c / R → 76 * c ^ 3 ≤ c' →
        |log ((fun b => b * halleyFactor S n u b)^[k + 1] b) - log bs| ≤ c' / R := fun k c c' h1 h2 => by
      rw [Function.iterate_succ_apply']
      exact ((one _ (H.1 k).1 (H.1 k).2).2.2).trans (numH _ c c' (abs_nonneg _) h1 h2)
    have s1 := st 0 (1 / 120) 4.5e-5 start (by norm_num)
    have s2 := st 1 4.5e-5 7e-12 s1 (by norm_num)
    have s3 := st 2 7e-12 2.7e-32 s2 (by norm_num)
    exact ⟨H.2, s1, s2, s3, st 3 2.7e-32 1.5e-93 s3 (by norm_num)⟩

omit h0 in
/-- **The start of Theorem 6**: a place on the grid, `128 ν b M ≤ i` and `b ≤ b* ≤ (1 + 1 / i) b`, is near enough. -/
theorem grid_near {b : ℝ} (hb : 0 < b) {i : ℝ} (hi : 128 * nu * (b * u j) ≤ i) (h1 : b ≤ bs) (h2 : bs ≤ (1 + 1 / i) * b) :
    |log b - log bs| ≤ 1 / (120 * R) := by
  obtain ⟨n1, -, R1⟩ := R_ge hn hDS hj hmax hu hbs hroot hnu hR hD
  have hR0 : 0 < R := by linarith
  have hbu : 0 < b * u j := mul_pos hb hu
  have i0 : 0 < i := lt_of_lt_of_le (by positivity) hi
  -- `i` is above 64, as `R` is at least 1
  have q1 : R * 128 ≤ i * (1 + 1 / i) := by
    have k := mul_le_mul_of_nonneg_right h2 hu.le
    have k2 := mul_le_mul_of_nonneg_left k (show 0 ≤ nu by linarith)
    rw [← hR] at k2
    have k3 : nu * ((1 + 1 / i) * b * u j) * 128 = 128 * nu * (b * u j) * (1 + 1 / i) := by ring
    have k4 := mul_le_mul_of_nonneg_right hi (show 0 ≤ 1 + 1 / i by positivity)
    linarith
  have q2 : i * (1 + 1 / i) = i + 1 := by field_simp
  rw [q2] at q1
  have q3 : 120 * R ≤ i := by linarith
  rw [abs_of_nonpos (sub_nonpos.mpr (log_le_log hb h1)), neg_sub, ← log_div hbs.ne' hb.ne']
  have q4 : bs / b ≤ 1 + 1 / i := (div_le_iff₀ hb).mpr h2
  have q5 := log_le_log (div_pos hbs hb) q4
  have q6 := log_le_sub_one_of_pos (show 0 < 1 + 1 / i by positivity)
  have q7 : 1 / i ≤ 1 / (120 * R) := one_div_le_one_div_of_le (by positivity) q3
  linarith

omit h0 in
/-- **The end of Theorem 7**: a look with an error of at most `1 / (128 ν B)`, `B` not below `b* M`, is near enough for the factors to go on alone. -/
theorem look_near {b B : ℝ} (hb : 0 < b) (hB : bs * u j ≤ B) (hlook : |lookOff S n u b| ≤ 1 / (128 * nu * B)) : |log b - log bs| ≤ 1 / (120 * R) := by
  obtain ⟨n1, v1, R1⟩ := R_ge hn hDS hj hmax hu hbs hroot hnu hR hD
  have hR0 : 0 < R := by linarith
  have k := (look_error hn ⟨j, hj, hu⟩ hbs hroot hb).trans hlook
  have k2 : 1 / (128 * nu * B) ≤ 1 / (128 * R) := by
    refine one_div_le_one_div_of_le (by positivity) ?_
    rw [hR]
    have := mul_le_mul_of_nonneg_left hB (show 0 ≤ nu by linarith)
    linarith
  have k3 := k.trans k2
  set e := 1 / (128 * R) with he
  have e1 : e ≤ 1 / 128 := one_div_le_one_div_of_le (by norm_num) (by linarith)
  have e2 : 1 / (120 * R) = 128 / 120 * e := by rw [he]; field_simp
  have e0 : 0 < e := by positivity
  rw [abs_le] at k3
  have p : 0 < b / bs := div_pos hb hbs
  have l1 := log_le_sub_one_of_pos p
  have l2 := one_sub_inv_le_log_of_pos p
  have l3 : (b / bs)⁻¹ ≤ 1 + 128 / 120 * e := by
    rw [inv_le_iff_one_le_mul₀ p]
    nlinarith [k3.1]
  rw [← log_div hb.ne' hbs.ne', e2, abs_le]
  constructor <;> linarith [k3.2]

end Near

end Surpyval

#print axioms Surpyval.newton_near
#print axioms Surpyval.halley_near
#print axioms Surpyval.near_moments
#print axioms Surpyval.factors_near
#print axioms Surpyval.products_converge
#print axioms Surpyval.grid_near
#print axioms Surpyval.look_near
