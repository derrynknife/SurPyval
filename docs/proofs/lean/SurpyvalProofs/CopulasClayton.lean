import SurpyvalProofs.CopulasPowers

/-!
# The Clayton and the Gumbel copula, and independence

Their generators, as in the proof of Lemma 1 of `docs/proofs/copulas.rst`, with the properties that
Theorem 1 needs: `Gen.Good` at every parameter and `Runs` towards perfect dependence.
-/

open Set Filter Topology Polynomial

namespace Surpyval.CopulasRows

/-! ## Small limits -/

/-- `θ (e^(x/θ) - 1)` tends to the limit of `x`. -/
lemma exp_step {x : ℝ → ℝ} {c : ℝ} (hx : Tendsto x atTop (𝓝 c)) :
    Tendsto (fun θ => θ * (Real.exp (x θ / θ) - 1)) atTop (𝓝 c) := by
  have small : Tendsto (fun θ => x θ / θ) atTop (𝓝 0) := by
    simpa [div_eq_mul_inv] using hx.mul tendsto_inv_atTop_zero
  have hd := (Real.hasDerivAt_exp 0).tendsto_slope_zero
  rw [Real.exp_zero] at hd
  -- the slope of `exp`, as a function that is 1 at 0
  have key : Tendsto (fun y : ℝ => if y = 0 then 1 else (Real.exp y - 1) / y) (𝓝 0) (𝓝 1) := by
    rw [← nhdsNE_sup_pure, tendsto_sup]
    refine ⟨hd.congr' ?_, tendsto_pure_left.mpr fun s hs => by simpa using mem_of_mem_nhds hs⟩
    filter_upwards [self_mem_nhdsWithin] with y hy
    simp only [zero_add, smul_eq_mul]
    rw [ite_eq_right (show ¬y = 0 from hy)]; field_simp
  have := hx.mul (key.comp small)
  rw [mul_one] at this
  refine this.congr' ?_
  filter_upwards [eventually_ne_atTop 0] with θ h
  simp only [Function.comp]
  by_cases h0 : x θ = 0
  · simp [h0]
  · rw [ite_eq_right (div_ne_zero h0 h)]; field_simp

/-- A constant times `e^(-2dθ)` is below `e^(-dθ)` from some `θ` on. -/
lemma small_of_twice {d C : ℝ} (hd : 0 < d) :
    ∀ᶠ θ in atTop, C * Real.exp (-(2 * d * θ)) ≤ Real.exp (-(d * θ)) := by
  have := (Real.tendsto_exp_atTop.comp (tendsto_id.const_mul_atTop hd)).eventually_ge_atTop C
  filter_upwards [this] with θ h
  simp only [Function.comp, id] at h
  calc C * Real.exp (-(2 * d * θ)) ≤ Real.exp (d * θ) * Real.exp (-(2 * d * θ)) :=
        mul_le_mul_of_nonneg_right h (Real.exp_pos _).le
    _ = _ := by rw [← Real.exp_add]; ring_nf

/-- `x^θ` tends to 0 for `0 ≤ x < 1`. -/
lemma rpow_to_zero {x : ℝ} (h0 : 0 < x) (h1 : x < 1) :
    Tendsto (fun θ : ℝ => x ^ θ) atTop (𝓝 0) := by
  have : Tendsto (fun θ : ℝ => Real.exp (-(-Real.log x * θ))) atTop (𝓝 0) :=
    Real.tendsto_exp_neg_atTop_nhds_zero.comp
      (tendsto_id.const_mul_atTop (neg_pos.mpr (Real.log_neg h0 h1)))
  refine this.congr fun θ => ?_
  rw [Real.rpow_def_of_pos h0]; ring_nf

/-! ## Independence -/

/-- `psi t = e^(-t)`. -/
noncomputable def indep : Gen := ⟨fun _ t => Real.exp (-t), fun u => -Real.log u, fun u => u⁻¹⟩

lemma indep_good : indep.Good where
  chain k t _ := by simpa [indep] using (hasDerivAt_id t).neg.exp
  pos _ _ _ := Real.exp_pos _
  zero := by simp [indep]
  cont := by simp only [indep]; fun_prop
  inv u hu := by simp [indep, Real.exp_log hu.1]
  falls := ⟨by simp [indep], fun a ha b hb h => neg_lt_neg (Real.log_lt_log ha.1 h)⟩
  slope u hu := (Real.hasDerivAt_log hu.1.ne').neg
  gpos u hu := inv_pos.mpr hu.1

/-! ## Clayton -/

/-- `psi t = (1 + θ t)^(-1/θ)`. -/
noncomputable def clayton (θ : ℝ) : Gen where
  D k t := (∏ i ∈ Finset.range k, (1 + i * θ)) * (1 + θ * t) ^ (-(1 / θ) - k)
  tau u := (u ^ (-θ) - 1) / θ
  g u := u ^ (-θ - 1)

lemma clayton_good {θ : ℝ} (h : 0 < θ) : (clayton θ).Good where
  chain k t ht := by
    have p : 0 < 1 + θ * t := by positivity
    have d0 : HasDerivAt (fun t : ℝ => 1 + θ * t) θ t := by
      simpa using ((hasDerivAt_id t).const_mul θ).const_add 1
    have := (d0.rpow_const (p := -(1 / θ) - k) (Or.inl p.ne')).const_mul
      (∏ i ∈ Finset.range k, (1 + (i : ℝ) * θ))
    refine this.congr_deriv ?_
    simp only [clayton, Finset.prod_range_succ]
    have e : (-(1 / θ) - ((k + 1 : ℕ) : ℝ)) = -(1 / θ) - k - 1 := by push_cast; ring
    have e' : θ * (-(1 / θ) - k) = -(1 + k * θ) := by have := h.ne'; field_simp; ring
    rw [e, e']; ring
  pos k t ht := mul_pos (Finset.prod_pos fun i _ => by positivity)
    (Real.rpow_pos_of_pos (by positivity) _)
  zero := by simp [clayton]
  cont := by
    refine ContinuousOn.mul continuousOn_const (ContinuousOn.rpow_const (by fun_prop) ?_)
    intro t ht
    have : 0 ≤ θ * t := mul_nonneg h.le ht
    exact Or.inl (by linarith)
  inv u hu := by
    have := h.ne'
    simp only [clayton, Finset.range_zero, Finset.prod_empty, one_mul, Nat.cast_zero, sub_zero]
    rw [mul_div_cancel₀ _ this, add_sub_cancel, ← Real.rpow_mul hu.1.le]
    have : -θ * -(1 / θ) = 1 := by field_simp
    rw [this, Real.rpow_one]
  falls := ⟨by simp [clayton], fun a ha b hb hab => by
    have := Real.rpow_lt_rpow_of_neg ha.1 hab (neg_lt_zero.mpr h)
    exact div_lt_div_of_pos_right (by linarith) h⟩
  slope u hu := by
    have := ((Real.hasDerivAt_rpow_const (p := -θ) (Or.inl hu.1.ne')).sub_const 1).div_const θ
    refine this.congr_deriv ?_
    simp only [clayton]
    have := h.ne'
    field_simp
  gpos u hu := Real.rpow_pos_of_pos hu.1 _

/-- The Clayton runs to perfect dependence, with `γ u = u`. -/
theorem clayton_runs : Runs clayton (fun u => u) where
  good := (eventually_gt_atTop 0).mono fun _ => clayton_good
  gpos u hu := hu.1
  ratio u hu := by
    have z := rpow_to_zero hu.1 hu.2
    have : Tendsto (fun θ : ℝ => u⁻¹ * (1 - u ^ θ)⁻¹) atTop (𝓝 (u⁻¹ * (1 - 0)⁻¹)) :=
      ((z.const_sub 1).inv₀ (by norm_num)).const_mul _
    simp only [sub_zero, inv_one, mul_one] at this
    refine this.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with θ h
    have hp := Real.rpow_pos_of_pos hu.1 θ
    have hp1 := Real.rpow_lt_one hu.1.le hu.2 h
    simp only [clayton]
    rw [Real.rpow_sub_one hu.1.ne', Real.rpow_neg hu.1.le, mul_div_cancel₀ _ h.ne']
    have h1 : 1 - u ^ θ ≠ 0 := by linarith
    have h2 : (u ^ θ)⁻¹ - 1 ≠ 0 := by
      have := one_lt_inv_iff₀.mpr ⟨hp, hp1⟩
      linarith
    have := hu.1.ne'
    have := hp.ne'
    field_simp
  apart u w hu huw hw := by
    have hw0 := hu.trans huw
    have lr : 0 < Real.log (w / u) := Real.log_pos ((one_lt_div hu).mpr huw)
    have hu1 := huw.trans_le hw
    refine ⟨Real.log (w / u) / 2, by positivity, ?_⟩
    filter_upwards [small_of_twice (C := 2) (half_pos lr), eventually_gt_atTop 0,
      (rpow_to_zero hu hu1).eventually_le_const (show (0 : ℝ) < 1 / 2 by norm_num)] with θ h1 h h2
    have pu := Real.rpow_pos_of_pos hu θ
    have pw := Real.rpow_pos_of_pos hw0 θ
    have e : Real.exp (-(2 * (Real.log (w / u) / 2) * θ)) = u ^ θ / w ^ θ := by
      rw [Real.log_div hw0.ne' hu.ne', Real.rpow_def_of_pos hu, Real.rpow_def_of_pos hw0,
        ← Real.exp_sub]
      congr 1; ring
    rw [e] at h1
    simp only [clayton]
    rw [Real.rpow_neg hw0.le, Real.rpow_neg hu.le, mul_div_assoc']
    refine div_le_div_of_nonneg_right ?_ h.le
    have h3 : (u ^ θ)⁻¹ / 2 ≤ (u ^ θ)⁻¹ - 1 := by
      have : 2 ≤ (u ^ θ)⁻¹ := by
        rw [le_inv_comm₀ two_pos pu]; linarith
      linarith
    calc (w ^ θ)⁻¹ - 1 ≤ (w ^ θ)⁻¹ := by linarith
      _ = 2 * (u ^ θ / w ^ θ) * ((u ^ θ)⁻¹ / 2) := by field_simp
      _ ≤ _ := mul_le_mul h1 h3 (by positivity) (Real.exp_pos _).le
  near u hu t ht := by
    have z := rpow_to_zero hu.1 hu.2
    have a : Tendsto (fun θ : ℝ => t + (1 - t) * u ^ θ) atTop (𝓝 t) := by
      simpa using (z.const_mul (1 - t)).const_add t
    have b := (exp_step ((a.log ht.ne').neg)).const_mul u
    have e : u * -Real.log t = -(u * Real.log t) := by ring
    rw [e] at b
    refine b.congr' ?_
    filter_upwards [eventually_gt_atTop 0, a.eventually_const_lt ht] with θ h pos
    have pu := Real.rpow_pos_of_pos hu.1 θ
    simp only [clayton, Finset.range_zero, Finset.prod_empty, one_mul, Nat.cast_zero, sub_zero]
    have e1 : 1 + θ * (t * ((u ^ (-θ) - 1) / θ)) = u ^ (-θ) * (t + (1 - t) * u ^ θ) := by
      rw [Real.rpow_neg hu.1.le]
      have := h.ne'
      have := pu.ne'
      field_simp
      ring
    rw [e1, Real.mul_rpow (Real.rpow_pos_of_pos hu.1 _).le pos.le, ← Real.rpow_mul hu.1.le]
    have e2 : -θ * -(1 / θ) = 1 := by have := h.ne'; field_simp
    rw [e2, Real.rpow_one, Real.rpow_def_of_pos pos]
    have e3 : Real.log (t + (1 - t) * u ^ θ) * -(1 / θ) = -Real.log (t + (1 - t) * u ^ θ) / θ := by
      ring
    rw [e3]; ring

/-! ## Gumbel -/

/-- The polynomials `q_k` of the page. -/
noncomputable def gumbelPoly (θ : ℝ) : ℕ → ℝ[X]
  | 0 => 1
  | k + 1 => (C (k * θ) + X) * gumbelPoly θ k - X * derivative (gumbelPoly θ k)

/-- `psi t = e^(-t^(1/θ))`. -/
noncomputable def gumbel (θ : ℝ) : Gen where
  D k t := ((θ * t) ^ k)⁻¹ * (Real.exp (-t ^ (1 / θ)) * (gumbelPoly θ k).eval (t ^ (1 / θ)))
  tau u := (-Real.log u) ^ θ
  g u := θ * (-Real.log u) ^ (θ - 1) * u⁻¹

/-- No coefficient of `q_k` is negative, its degree is `k` and its first coefficient 1. -/
lemma gumbelPoly_coeff {θ : ℝ} (h : 1 ≤ θ) (k : ℕ) : (∀ j, 0 ≤ (gumbelPoly θ k).coeff j) ∧
    (∀ j > k, (gumbelPoly θ k).coeff j = 0) ∧ (gumbelPoly θ k).coeff k = 1 := by
  induction k with
  | zero =>
    refine ⟨fun j => ?_, fun j hj => ?_, ?_⟩
    · simp only [gumbelPoly, coeff_one]; split_ifs <;> norm_num
    · simp only [gumbelPoly, coeff_one]; rw [ite_eq_right (by omega)]
    · simp [gumbelPoly]
  | succ k ih =>
    obtain ⟨h1, h2, h3⟩ := ih
    have c0 : (gumbelPoly θ (k + 1)).coeff 0 = k * θ * (gumbelPoly θ k).coeff 0 := by
      simp [gumbelPoly, add_mul]
    have cs : ∀ j, (gumbelPoly θ (k + 1)).coeff (j + 1)
        = (k * θ - (j + 1)) * (gumbelPoly θ k).coeff (j + 1) + (gumbelPoly θ k).coeff j := by
      intro j
      simp only [gumbelPoly, add_mul, coeff_sub, coeff_add, coeff_C_mul, coeff_X_mul,
        coeff_derivative]
      ring
    refine ⟨fun j => ?_, fun j hj => ?_, ?_⟩
    · cases j with
      | zero => rw [c0]; exact mul_nonneg (by positivity) (h1 0)
      | succ j =>
        rw [cs]
        rcases le_or_gt (j + 1) k with hj | hj
        · have : ((j : ℝ) + 1) ≤ k * θ := by
            have a : ((j : ℝ) + 1) ≤ k := by exact_mod_cast hj
            nlinarith [Nat.cast_nonneg (α := ℝ) k]
          exact add_nonneg (mul_nonneg (by linarith) (h1 _)) (h1 _)
        · rw [h2 _ hj, mul_zero, zero_add]; exact h1 j
    · obtain ⟨j, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : j ≠ 0)
      rw [Nat.succ_eq_add_one, cs, h2 _ (by omega), h2 _ (by omega)]; ring
    · rw [cs, h2 _ (by omega), h3]; ring

lemma gumbelPoly_pos {θ : ℝ} (h : 1 ≤ θ) (k : ℕ) {a : ℝ} (ha : 0 < a) :
    0 < (gumbelPoly θ k).eval a := by
  obtain ⟨h1, -, h3⟩ := gumbelPoly_coeff h k
  rw [eval_eq_sum_range]
  refine Finset.sum_pos' (fun j _ => mul_nonneg (h1 j) (pow_pos ha j).le) ⟨k, ?_, ?_⟩
  · rw [Finset.mem_range, Nat.lt_succ_iff]
    exact le_natDegree_of_ne_zero (by rw [h3]; norm_num)
  · rw [h3]; positivity

lemma gumbel_good {θ : ℝ} (h : 1 ≤ θ) : (gumbel θ).Good := by
  have h0 : 0 < θ := by linarith
  refine
  { chain := fun k t ht => ?_
    pos := fun k t ht => mul_pos (inv_pos.mpr (by positivity))
      (mul_pos (Real.exp_pos _) (gumbelPoly_pos h k (Real.rpow_pos_of_pos ht _)))
    zero := by
      have := h0.ne'
      simp [gumbel, gumbelPoly, Real.zero_rpow (inv_ne_zero this)]
    cont := ?_
    inv := fun u hu => ?_
    falls := ⟨by simp [gumbel, Real.zero_rpow h0.ne'], fun a ha b hb hab => ?_⟩
    slope := fun u hu => ?_
    gpos := fun u hu => ?_ }
  · set A := t ^ (1 / θ) with hA
    have dA : HasDerivAt (fun t : ℝ => t ^ (1 / θ)) (A / (θ * t)) t := by
      refine (Real.hasDerivAt_rpow_const (p := 1 / θ) (Or.inl ht.ne')).congr_deriv ?_
      rw [Real.rpow_sub_one ht.ne', hA]; field_simp
    have d1 : HasDerivAt (fun t : ℝ => ((θ * t) ^ k)⁻¹)
        (-(k / t) * ((θ * t) ^ k)⁻¹) t := by
      have := ((((hasDerivAt_id t).const_mul θ).fun_pow k).fun_inv
        (pow_ne_zero k (mul_pos h0 ht).ne'))
      refine this.congr_deriv ?_
      simp only [id, mul_one]
      cases k with
      | zero => simp
      | succ k =>
        have := ht.ne'
        have := h0.ne'
        simp only [Nat.add_one_sub_one]
        field_simp
        ring
    have d2 := dA.fun_neg.exp.fun_mul (((gumbelPoly θ k).hasDerivAt A).comp t dA)
    refine (d1.fun_mul d2).congr_deriv ?_
    have := ht.ne'
    have := h0.ne'
    simp only [gumbel, gumbelPoly, eval_sub, eval_mul, eval_add, eval_C, eval_X, ← hA, pow_succ,
      Function.comp]
    field_simp
    ring
  · have : ContinuousOn (fun t : ℝ => Real.exp (-t ^ (1 / θ))) (Ici 0) := by
      refine (ContinuousOn.rpow_const (by fun_prop) fun t _ => Or.inr (by positivity)).neg.rexp
    refine this.congr fun t _ => ?_
    simp [gumbel, gumbelPoly]
  · have x0 : 0 ≤ -Real.log u := neg_nonneg.mpr (Real.log_nonpos hu.1.le hu.2)
    simp only [gumbel, gumbelPoly, pow_zero, inv_one, one_mul, eval_one, mul_one]
    rw [← Real.rpow_mul x0, mul_one_div_cancel h0.ne', Real.rpow_one, neg_neg, Real.exp_log hu.1]
  · exact Real.rpow_lt_rpow (neg_nonneg.mpr (Real.log_nonpos hb.1.le hb.2))
      (neg_lt_neg (Real.log_lt_log ha.1 hab)) h0
  · have x0 : 0 < -Real.log u := neg_pos.mpr (Real.log_neg hu.1 hu.2)
    refine ((Real.hasDerivAt_log hu.1.ne').fun_neg.rpow_const (p := θ) (Or.inl x0.ne')).congr_deriv ?_
    simp only [gumbel]; ring
  · have x0 : 0 < -Real.log u := neg_pos.mpr (Real.log_neg hu.1 hu.2)
    exact mul_pos (mul_pos h0 (Real.rpow_pos_of_pos x0 _)) (inv_pos.mpr hu.1)

/-- The Gumbel runs to perfect dependence, with `γ u = -u log u`. -/
theorem gumbel_runs : Runs gumbel (fun u => -(u * Real.log u)) where
  good := (eventually_ge_atTop 1).mono fun _ => gumbel_good
  gpos u hu := neg_pos.mpr (mul_neg_of_pos_of_neg hu.1 (Real.log_neg hu.1 hu.2))
  ratio u hu := by
    have x0 : 0 < -Real.log u := neg_pos.mpr (Real.log_neg hu.1 hu.2)
    refine tendsto_const_nhds.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with θ h
    simp only [gumbel]
    rw [Real.rpow_sub_one x0.ne']
    have := (Real.rpow_pos_of_pos x0 θ).ne'
    have := hu.1.ne'
    have := h.ne'
    have : Real.log u ≠ 0 := by linarith
    field_simp
  apart u w hu huw hw := by
    have hu1 := huw.trans_le hw
    have x0 : 0 < -Real.log u := neg_pos.mpr (Real.log_neg hu hu1)
    rcases hw.eq_or_lt with rfl | hw1
    · refine ⟨1, one_pos, ?_⟩
      filter_upwards [eventually_gt_atTop 0] with θ h
      simp only [gumbel, Real.log_one, neg_zero, Real.zero_rpow h.ne']
      positivity
    · have y0 : 0 < -Real.log w := neg_pos.mpr (Real.log_neg (hu.trans huw) hw1)
      have lt : -Real.log w < -Real.log u := neg_lt_neg (Real.log_lt_log hu huw)
      refine ⟨Real.log (-Real.log u) - Real.log (-Real.log w),
        sub_pos.mpr (Real.log_lt_log y0 lt), Eventually.of_forall fun θ => ?_⟩
      simp only [gumbel]
      rw [Real.rpow_def_of_pos x0, Real.rpow_def_of_pos y0, ← Real.exp_add]
      exact le_of_eq (by ring_nf)
  near u hu t ht := by
    have x0 : 0 < -Real.log u := neg_pos.mpr (Real.log_neg hu.1 hu.2)
    have a := (exp_step (tendsto_const_nhds (x := Real.log t))).const_mul (Real.log u)
    have b := (exp_step a).const_mul u
    have e : u * (Real.log u * Real.log t) = -(-(u * Real.log u) * Real.log t) := by ring
    rw [e] at b
    refine b.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with θ h
    have h' := h.ne'
    simp only [gumbel, gumbelPoly, pow_zero, inv_one, one_mul, eval_one, mul_one]
    rw [Real.mul_rpow ht.le (Real.rpow_pos_of_pos x0 _).le, ← Real.rpow_mul x0.le,
      mul_one_div_cancel h', Real.rpow_one, Real.rpow_def_of_pos ht]
    have e1 : Real.log u * (θ * (Real.exp (Real.log t / θ) - 1)) / θ
        = Real.log u * Real.exp (Real.log t / θ) - Real.log u := by field_simp
    rw [e1, Real.exp_sub, Real.exp_log hu.1]
    have e2 : -(Real.exp (Real.log t * (1 / θ)) * -Real.log u)
        = Real.log u * Real.exp (Real.log t / θ) := by rw [mul_one_div]; ring
    rw [e2]
    have := hu.1.ne'
    field_simp

end Surpyval.CopulasRows

#print axioms Surpyval.CopulasRows.clayton_runs
#print axioms Surpyval.CopulasRows.gumbel_runs
