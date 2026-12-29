import SurpyvalProofs.CopulasOrderTwo

/-!
# Past the last point: the Gaussian of two series

`docs/proofs/copulas.rst`, after Theorem 5, "Past `x_m`", in `η = artanh ρ ≥ 0`. For `η < 0` one
series is turned (`like_turn`).
-/

open Set Filter Topology MeasureTheory

namespace Surpyval.CopulasGauss

open CopulasPeaks

lemma tanh_mem (z : ℝ) : Real.tanh z ∈ Ioo (-1 : ℝ) 1 := ⟨Real.neg_one_lt_tanh z, Real.tanh_lt_one z⟩

lemma one_sub_tanh (z : ℝ) : 1 - Real.tanh z ^ 2 = 1 / Real.cosh z ^ 2 := by
  have c := (Real.cosh_pos z).ne'
  have := Real.cosh_sq z
  rw [Real.tanh_eq_sinh_div_cosh]; field_simp; linarith

lemma spread_tanh (z : ℝ) : spread (Real.tanh z) = 1 / Real.cosh z := by
  rw [spread, one_sub_tanh, one_div, ← inv_pow, Real.sqrt_sq (inv_pos.mpr (Real.cosh_pos z)).le, one_div]

lemma tanh_le {x y : ℝ} (h : x ≤ y) : Real.tanh x ≤ Real.tanh y := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.tanh_eq_sinh_div_cosh,
    div_le_div_iff₀ (Real.cosh_pos x) (Real.cosh_pos y)]
  have := Real.sinh_sub y x
  have : 0 ≤ Real.sinh (y - x) := Real.sinh_nonneg_iff.mpr (by linarith)
  linarith

/-! ## Seen in both -/

/-- The log density in `η`: the form of Lemma 4 that the page uses here. -/
theorem gauss_eta (z a b : ℝ) : Real.log (gauss (Real.tanh z) a b) = Real.log (Real.cosh z)
    + (a ^ 2 + b ^ 2) / 4
    - (Real.exp (2 * z) * (a - b) ^ 2 + Real.exp (-(2 * z)) * (a + b) ^ 2) / 8 := by
  have c := Real.cosh_pos z
  have q := one_sub_tanh z
  rw [log_gauss (tanh_mem z), q, one_div (Real.cosh z ^ 2), Real.log_inv, Real.log_pow]
  have e1 : Real.exp (2 * z) = (Real.cosh z + Real.sinh z) ^ 2 := by
    rw [Real.cosh_add_sinh, ← Real.exp_natCast_mul]; norm_num
  have e2 : Real.exp (-(2 * z)) = (Real.cosh z - Real.sinh z) ^ 2 := by
    rw [Real.cosh_sub_sinh, ← Real.exp_natCast_mul]; congr 1; push_cast; ring
  have s := Real.cosh_sq z
  rw [e1, e2, Real.tanh_eq_sinh_div_cosh]
  have := c.ne'
  field_simp
  push_cast
  linear_combination (16 * (a ^ 2 + b ^ 2)) * s

lemma cosh_growth {x y : ℝ} (h : x ≤ y) : Real.log (Real.cosh y) - Real.log (Real.cosh x) ≤ y - x := by
  rw [← Real.log_div (Real.cosh_pos y).ne' (Real.cosh_pos x).ne',
    Real.log_le_iff_le_exp (div_pos (Real.cosh_pos y) (Real.cosh_pos x)), div_le_iff₀ (Real.cosh_pos x)]
  rw [Real.cosh_eq, Real.cosh_eq, mul_div_assoc', mul_add, ← Real.exp_add, ← Real.exp_add]
  have := Real.exp_le_exp.mpr (show -y ≤ y - x + -x by linarith)
  have e : y - x + x = y := by ring
  rw [e]; linarith

/-- `log cosh η ≤ η` for `η ≥ 0`. -/
lemma log_cosh_le {z : ℝ} (h : 0 ≤ z) : Real.log (Real.cosh z) ≤ z := by
  simpa using cosh_growth h

/-- **Past the last point** of copulas.rst, rows seen in both series, as the page has it: with the sums
`N` of the weights, `A` of `n (a - b)^2` and `B` of `n (a + b)^2`, `N η - (A e^(2η) + B e^(-2η)) / 8`
does not rise from a point on at which its slope is not above 0. -/
theorem seen_falls {N A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) {x y : ℝ} (hxy : x ≤ y)
    (h : N - (A * Real.exp (2 * x) - B * Real.exp (-(2 * x))) / 4 ≤ 0) :
    N * y - (A * Real.exp (2 * y) + B * Real.exp (-(2 * y))) / 8
      ≤ N * x - (A * Real.exp (2 * x) + B * Real.exp (-(2 * x))) / 8 := by
  have tangent : ∀ s t : ℝ, Real.exp s * (1 + (t - s)) ≤ Real.exp t := fun s t => by
    have := mul_le_mul_of_nonneg_left (Real.add_one_le_exp (t - s)) (Real.exp_pos s).le
    rw [← Real.exp_add] at this
    have e : s + (t - s) = t := by ring
    rw [e] at this; linarith
  have h1 := mul_le_mul_of_nonneg_left (tangent (2 * x) (2 * y)) hA
  have h2 := mul_le_mul_of_nonneg_left (tangent (-(2 * x)) (-(2 * y))) hB
  have h3 := mul_le_mul_of_nonneg_right h (sub_nonneg.mpr hxy)
  nlinarith

/-- What the code takes for them: `N log cosh η - A e^(2η) / 8`, which is no lower than the sum of the
log densities but for the constant, does not rise past `x` where `A e^(2x) / 4 ≥ N`. -/
theorem seen_falls_code {N A : ℝ} (hN : 0 ≤ N) (hA : 0 ≤ A) {x y : ℝ} (hxy : x ≤ y)
    (h : N ≤ A * Real.exp (2 * x) / 4) :
    N * Real.log (Real.cosh y) - A * Real.exp (2 * y) / 8
      ≤ N * Real.log (Real.cosh x) - A * Real.exp (2 * x) / 8 := by
  have h1 := mul_le_mul_of_nonneg_left (cosh_growth hxy) hN
  have h2 := mul_le_mul_of_nonneg_left (Real.add_one_le_exp (2 * y - 2 * x)) (Real.exp_pos (2 * x)).le
  rw [← Real.exp_add] at h2
  have e : 2 * x + (2 * y - 2 * x) = 2 * y := by ring
  rw [e] at h2
  have h3 := mul_le_mul_of_nonneg_left h2 hA
  have h4 := mul_le_mul_of_nonneg_right h (sub_nonneg.mpr hxy)
  nlinarith

/-- The two together, for the rows: from `x` on the log-likelihood of the rows seen in both series is
at most the bound at `x`. -/
theorem gauss_far {I : Type*} [Fintype I] {n a b : I → ℝ} (hn : ∀ i, 0 ≤ n i) {x y : ℝ} (hx : 0 ≤ x)
    (hxy : x ≤ y)
    (h : ∑ i, n i - ((∑ i, n i * (a i - b i) ^ 2) * Real.exp (2 * x)
      - (∑ i, n i * (a i + b i) ^ 2) * Real.exp (-(2 * x))) / 4 ≤ 0) :
    gaussLik n a b (Real.tanh y) ≤ (∑ i, n i * (a i ^ 2 + b i ^ 2)) / 4 + (∑ i, n i) * x
      - ((∑ i, n i * (a i - b i) ^ 2) * Real.exp (2 * x)
        + (∑ i, n i * (a i + b i) ^ 2) * Real.exp (-(2 * x))) / 8 := by
  have e : gaussLik n a b (Real.tanh y) = (∑ i, n i) * Real.log (Real.cosh y)
      + (∑ i, n i * (a i ^ 2 + b i ^ 2)) / 4
      - ((∑ i, n i * (a i - b i) ^ 2) * Real.exp (2 * y)
        + (∑ i, n i * (a i + b i) ^ 2) * Real.exp (-(2 * y))) / 8 := by
    simp only [gaussLik, gauss_eta, Finset.sum_mul, Finset.sum_div, ← Finset.sum_add_distrib,
      ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have N := Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => hn i
  have h1 := mul_le_mul_of_nonneg_left (log_cosh_le (hx.trans hxy)) N
  have h2 := seen_falls (N := ∑ i, n i)
    (Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => mul_nonneg (hn i) (sq_nonneg (a i - b i)))
    (Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => mul_nonneg (hn i) (sq_nonneg (a i + b i))) hxy h
  rw [e]; linarith

/-! ## Seen in one -/

/-- The chance is that below `w = b cosh η - a sinh η`. -/
lemma cond_eta (z a b : ℝ) : cond (Real.tanh z) a ⊥ b
    = area (b * Real.cosh z - a * Real.sinh z) / allArea := by
  rw [cond_below, spread_tanh, Real.tanh_eq_sinh_div_cosh]
  have := (Real.cosh_pos z).ne'
  congr 2; field_simp

lemma cond_eta' (z a b : ℝ) : cond (Real.tanh z) a b ⊤
    = area (-(b * Real.cosh z - a * Real.sinh z)) / allArea := by
  have e : cond (Real.tanh z) a b ⊤ = 1 - cond (Real.tanh z) a ⊥ b := by
    have := allArea_pos.ne'
    simp only [cond, normalChance, std_top, areaE_top, std_bot, areaE_bot]
    field_simp; ring
  have := allArea_pos.ne'
  rw [e, cond_eta, area_neg]; field_simp

lemma w_falls {a b x y : ℝ} (hxy : x ≤ y) (h1 : b < a) (h2 : b * Real.tanh x < a) :
    b * Real.cosh y - a * Real.sinh y ≤ b * Real.cosh x - a * Real.sinh x := by
  -- `b sinh η - a cosh η < 0` from `x` on
  have anti : AntitoneOn (fun z => b * Real.cosh z - a * Real.sinh z) (Ici x) := by
    refine antitoneOn_of_deriv_nonpos (convex_Ici x) (by fun_prop) (by fun_prop) fun z hz => ?_
    rw [interior_Ici] at hz
    have hz' : x < z := hz
    rw [(((Real.hasDerivAt_cosh z).const_mul b).fun_sub ((Real.hasDerivAt_sinh z).const_mul a)).deriv]
    have t : b * Real.tanh z ≤ a := by
      rcases le_or_gt 0 b with hb | hb
      · have := (tanh_mem z).2
        nlinarith
      · have := tanh_le hz'.le
        nlinarith
    rw [Real.tanh_eq_sinh_div_cosh, mul_div_assoc', div_le_iff₀ (Real.cosh_pos z)] at t
    linarith
  exact anti self_mem_Ici (mem_Ici.mpr hxy) hxy

/-- **Past the last point** of copulas.rst, a row seen in one series at the score `a`, the other below
`b`: where the slope of `w` is below 0 at `x` and stays so (`b < a` and `b tanh x < a`), the chance does
not rise from `x` on. -/
theorem one_far {a b x y : ℝ} (hxy : x ≤ y) (h1 : b < a) (h2 : b * Real.tanh x < a) :
    cond (Real.tanh y) a ⊥ b ≤ cond (Real.tanh x) a ⊥ b := by
  rw [cond_eta, cond_eta]
  exact div_le_div_of_nonneg_right (area_mono (w_falls hxy h1 h2)) allArea_pos.le

/-- The same with the other above `b`. -/
theorem one_far' {a b x y : ℝ} (hxy : x ≤ y) (h1 : a < b) (h2 : a < b * Real.tanh x) :
    cond (Real.tanh y) a b ⊤ ≤ cond (Real.tanh x) a b ⊤ := by
  rw [cond_eta', cond_eta']
  have := w_falls (a := -a) (b := -b) hxy (by linarith) (by linarith)
  exact div_le_div_of_nonneg_right (area_mono (by linarith)) allArea_pos.le

/-! ## Larger ranges, and rows seen in none -/

lemma cond_wider {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (x : ℝ) {a b a' b' : EReal} (h1 : a' ≤ a)
    (h2 : b ≤ b') : cond r x a b ≤ cond r x a' b' := by
  have m := areaE_strictMono.monotone
  have s := (std_strictMono (m := r * x) (spread_pos hr)).monotone
  exact div_le_div_of_nonneg_right (by linarith [m (s h1), m (s h2)]) allArea_pos.le

lemma inside_wider (x : ℝ) {a b a' b' : EReal} (h1 : a' ≤ a) (h2 : b ≤ b') :
    inside a b x ≤ inside a' b' x := by
  unfold inside
  split_ifs with h h' <;> norm_num
  exact h' ⟨h1.trans_lt h.1, h.2.trans_le h2⟩

/-- **Past the last point**: with its ranges made larger a row is at least as likely. -/
theorem gauss_wider {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) {a b a' b' c d c' d' : EReal} (h1 : a' ≤ a)
    (h2 : b ≤ b') (h3 : c' ≤ c) (h4 : d ≤ d') (hcd : c < d) :
    like r (.range a b) (.range c d) ≤ like r (.range a' b') (.range c' d') := by
  have hcd' : c' < d' := (h3.trans_lt hcd).trans_le h4
  refine div_le_div_of_nonneg_right (integral_mono (under_integrable hr _ _ _ _ hcd)
    (under_integrable hr _ _ _ _ hcd') fun x => ?_) allArea_pos.le
  exact mul_le_mul (mul_le_mul_of_nonneg_right (inside_wider x h1 h2) (bell_pos x).le)
    (cond_wider hr x h3 h4) (cond_nonneg hr hcd).le
    (mul_nonneg (inside_nonneg _ _ x) (bell_pos x).le)

/-- The chance of one range. -/
noncomputable def length (a b : EReal) : ℝ := (∫ x, inside a b x * bell x) / allArea

/-- **Past the last point**: a row seen in no series is at most the length of the range of one. -/
theorem gauss_le_length {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) {a b c d : EReal} (hab : a < b)
    (hcd : c < d) : like r (.range a b) (.range c d) ≤ length a b ∧
      like r (.range a b) (.range c d) ≤ length c d := by
  have one : ∀ {a b c d : EReal}, a < b → c < d →
      like r (.range a b) (.range c d) ≤ length c d := fun h h' =>
    (gauss_wider hr bot_le le_top le_rfl le_rfl h').trans (alone hr h').le
  exact ⟨by rw [ranges_symm hr hab hcd]; exact one hcd hab, one hab hcd⟩

/-- **Past the last point**: a range up to `a` at most in the one series and from `b` at least in the
other: from `r` on the row is at most the chance at `r` that the one is below `a` and the other above
`b`. -/
theorem gauss_none_far {r s : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (hs : s ∈ Ioo (-1 : ℝ) 1) (hrs : r ≤ s)
    {a b : ℝ} {p q p' q' : EReal} (h2 : q ≤ a) (h3 : b ≤ p') (hpq : p' < q') :
    like s (.range p q) (.range p' q') ≤ like r (.range ⊥ a) (.range b ⊤) :=
  (gauss_wider hs bot_le h2 h3 le_top hpq).trans (gauss_below_above a b hr hs hrs)

/-- **The mass of a window** with one series turned: at least its limit. -/
theorem gauss_window_side {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (a b : ℝ) :
    length ⊥ a - length ⊥ b ≤ like r (.range ⊥ a) (.range b ⊤) := by
  have := (gauss_le_length hr (EReal.bot_lt_coe a) (EReal.bot_lt_coe b)).2
  rw [below_above hr]
  simp only [length, below] at this ⊢; linarith

end Surpyval.CopulasGauss

#print axioms Surpyval.CopulasGauss.gauss_eta
#print axioms Surpyval.CopulasGauss.gauss_far
#print axioms Surpyval.CopulasGauss.seen_falls_code
#print axioms Surpyval.CopulasGauss.one_far
#print axioms Surpyval.CopulasGauss.one_far'
#print axioms Surpyval.CopulasGauss.gauss_wider
#print axioms Surpyval.CopulasGauss.gauss_le_length
#print axioms Surpyval.CopulasGauss.gauss_none_far
#print axioms Surpyval.CopulasGauss.gauss_window_side
