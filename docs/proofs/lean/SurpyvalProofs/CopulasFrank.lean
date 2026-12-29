import SurpyvalProofs.CopulasClayton

/-!
# The Joe and the Frank copula

Their generators, as in the proof of Lemma 1 of `docs/proofs/copulas.rst`, with the properties that
Theorem 1 needs: `Gen.Good` at every parameter and `Runs` towards perfect dependence. Both have
`D (k + 1)` as a polynomial in `z = p / (1 - p)`, `p` a constant times `e^(-t)`.
-/

open Set Filter Topology Polynomial

namespace Surpyval.CopulasRows

/-- `P_1 = z` and `P_{k+1} = z (1 + z) P_k' - s z P_k`: `s = 1/θ` for the Joe and 0 for the
Frank. (`joePoly s k` is `P_{k+1}`.) -/
noncomputable def joePoly (s : ℝ) : ℕ → ℝ[X]
  | 0 => X
  | k + 1 => X * (1 + X) * derivative (joePoly s k) - C s * X * joePoly s k

/-- No coefficient is negative, there is no constant, and that of `z` is 1. -/
lemma joePoly_coeff {s : ℝ} (h : s ≤ 1) (k : ℕ) : (∀ j, 0 ≤ (joePoly s k).coeff j) ∧
    (joePoly s k).coeff 0 = 0 ∧ (joePoly s k).coeff 1 = 1 := by
  induction k with
  | zero =>
    refine ⟨fun j => ?_, by simp [joePoly], by simp [joePoly]⟩
    simp only [joePoly, coeff_X]; split_ifs <;> norm_num
  | succ k ih =>
    obtain ⟨h1, h2, h3⟩ := ih
    have e : joePoly s (k + 1) = X * (derivative (joePoly s k)
        + X * derivative (joePoly s k) - C s * joePoly s k) := by simp only [joePoly]; ring
    have c0 : (joePoly s (k + 1)).coeff 0 = 0 := by rw [e]; simp
    have c1 : (joePoly s (k + 1)).coeff 1 = 1 := by
      rw [e, coeff_X_mul]; simp [coeff_derivative, h2, h3]
    refine ⟨fun j => ?_, c0, c1⟩
    rcases j with _ | _ | j
    · rw [c0]
    · rw [zero_add, c1]; norm_num
    · rw [e, coeff_X_mul, coeff_sub, coeff_add, coeff_X_mul, coeff_C_mul, coeff_derivative,
        coeff_derivative]
      have a := h1 (j + 1 + 1)
      have b := h1 (j + 1)
      have c : (0 : ℝ) ≤ j := Nat.cast_nonneg j
      push_cast
      nlinarith [mul_nonneg a c, mul_nonneg b c, mul_nonneg b (sub_nonneg.mpr h)]

lemma joePoly_pos {s : ℝ} (h : s ≤ 1) (k : ℕ) {z : ℝ} (hz : 0 < z) :
    0 < (joePoly s k).eval z := by
  obtain ⟨h1, -, h3⟩ := joePoly_coeff h k
  rw [eval_eq_sum_range]
  refine Finset.sum_pos' (fun j _ => mul_nonneg (h1 j) (pow_pos hz j).le) ⟨1, ?_, ?_⟩
  · rw [Finset.mem_range, Nat.lt_succ_iff]
    exact le_natDegree_of_ne_zero (by rw [h3]; norm_num)
  · rw [h3]; positivity

/-! ## Limits for `y → 0` -/

lemma above_ne : Ioi (0 : ℝ) ⊆ {0}ᶜ := fun _ hy => ne_of_gt hy

lemma exp_below_one {x : ℝ} (h : x < 0) : Real.exp x < 1 := by
  rw [← Real.exp_zero]; exact Real.exp_lt_exp.mpr h

/-- `(1 - (1 - y)^t) / y → t`. -/
lemma power_slope (t : ℝ) : Tendsto (fun y : ℝ => (1 - (1 - y) ^ t) / y) (𝓝[>] 0) (𝓝 t) := by
  have d : HasDerivAt (fun y : ℝ => 1 - (1 - y) ^ t) t 0 := by
    have := (((hasDerivAt_id (0 : ℝ)).const_sub 1).rpow_const (p := t)
      (Or.inl (by norm_num))).const_sub 1
    simpa using this
  have := d.tendsto_slope_zero
  refine (this.mono_left (nhdsWithin_mono (0 : ℝ) above_ne)).congr fun y => ?_
  simp [div_eq_inv_mul]

/-- `-log (1 - y) / y → 1`. -/
lemma log_slope : Tendsto (fun y : ℝ => -Real.log (1 - y) / y) (𝓝[>] 0) (𝓝 1) := by
  have d : HasDerivAt (fun y : ℝ => -Real.log (1 - y)) 1 0 := by
    have := (((hasDerivAt_id (0 : ℝ)).const_sub 1).log (by norm_num)).fun_neg
    simpa using this
  have := d.tendsto_slope_zero
  refine (this.mono_left (nhdsWithin_mono (0 : ℝ) above_ne)).congr fun y => ?_
  simp [div_eq_inv_mul]

lemma le_neg_log {y : ℝ} (hy : y < 1) : y ≤ -Real.log (1 - y) := by
  linarith [Real.log_le_sub_one_of_pos (show 0 < 1 - y by linarith)]

lemma neg_log_le {y : ℝ} (h0 : 0 ≤ y) (hy : y ≤ 1 / 2) : -Real.log (1 - y) ≤ 2 * y := by
  have p : 0 < 1 - y := by linarith
  have := Real.log_le_sub_one_of_pos (inv_pos.mpr p)
  rw [Real.log_inv] at this
  have e : (1 - y)⁻¹ - 1 ≤ 2 * y := by
    rw [sub_le_iff_le_add, inv_le_iff_one_le_mul₀ p]; nlinarith
  linarith

/-! ## Joe -/

/-- `psi t = 1 - (1 - e^(-t))^(1/θ)`. -/
noncomputable def joe (θ : ℝ) : Gen where
  D k t := match k with
    | 0 => 1 - (1 - Real.exp (-t)) ^ (1 / θ)
    | k + 1 => (1 - Real.exp (-t)) ^ (1 / θ)
        * (joePoly (1 / θ) k).eval (Real.exp (-t) / (1 - Real.exp (-t))) / θ
  tau u := -Real.log (1 - (1 - u) ^ θ)
  g u := θ * (1 - u) ^ (θ - 1) / (1 - (1 - u) ^ θ)

/-- The slope of `z = p / (1 - p)`, `p = c e^(-t)`, is `-z (1 + z)`. -/
lemma odds_slope {c t : ℝ} (h : c * Real.exp (-t) < 1) :
    HasDerivAt (fun t => c * Real.exp (-t) / (1 - c * Real.exp (-t)))
      (-(c * Real.exp (-t) / (1 - c * Real.exp (-t))
        * (1 + c * Real.exp (-t) / (1 - c * Real.exp (-t))))) t := by
  have dp : HasDerivAt (fun t => c * Real.exp (-t)) (-(c * Real.exp (-t))) t := by
    simpa using ((hasDerivAt_id t).neg.exp).const_mul c
  have p : 1 - c * Real.exp (-t) ≠ 0 := by linarith
  refine (dp.fun_div (dp.const_sub 1) p).congr_deriv ?_
  field_simp
  ring

lemma joe_good {θ : ℝ} (h : 1 ≤ θ) : (joe θ).Good := by
  have h0 : 0 < θ := by linarith
  have hs : 1 / θ ≤ 1 := (div_le_one h0).mpr h
  have ex : ∀ t > (0 : ℝ), Real.exp (-t) < 1 := fun t ht => exp_below_one (by linarith)
  have base : ∀ u ∈ Ioc (0 : ℝ) 1, 0 ≤ (1 - u) ^ θ ∧ (1 - u) ^ θ < 1 := fun u hu =>
    ⟨Real.rpow_nonneg (by linarith [hu.2]) _,
      Real.rpow_lt_one (by linarith [hu.2]) (by linarith [hu.1]) h0⟩
  refine
  { chain := fun k t ht => ?_
    pos := fun k t ht => ?_
    zero := by have := h0.ne'; simp [joe, Real.zero_rpow (inv_ne_zero this)]
    cont := ?_
    inv := fun u hu => ?_
    falls := ⟨by simp [joe, Real.zero_rpow h0.ne'], fun a ha b hb hab => ?_⟩
    slope := fun u hu => ?_
    gpos := fun u hu => ?_ }
  · have e1 := ex t ht
    have p : 0 < 1 - Real.exp (-t) := by linarith
    have dp : HasDerivAt (fun t => 1 - Real.exp (-t)) (Real.exp (-t)) t := by
      simpa using ((hasDerivAt_id t).neg.exp).const_sub 1
    have dA := dp.rpow_const (p := 1 / θ) (Or.inl p.ne')
    cases k with
    | zero =>
      refine (dA.const_sub 1).congr_deriv ?_
      simp only [joe, joePoly, eval_X]
      rw [Real.rpow_sub_one p.ne']
      have := h0.ne'
      have := p.ne'
      field_simp
    | succ k =>
      have dz := odds_slope (c := 1) (t := t) (by simpa using e1)
      simp only [one_mul] at dz
      have := (dA.fun_mul (((joePoly (1 / θ) k).hasDerivAt _).comp t dz)).div_const θ
      refine this.congr_deriv ?_
      simp only [joe, joePoly, eval_sub, eval_mul, eval_add, eval_C, eval_X, eval_one,
        Function.comp]
      rw [Real.rpow_sub_one p.ne']
      have := h0.ne'
      have := p.ne'
      field_simp
      ring
  · have e1 := ex t ht
    have p : 0 < 1 - Real.exp (-t) := by linarith
    have p1 : 1 - Real.exp (-t) < 1 := by linarith [Real.exp_pos (-t)]
    cases k with
    | zero => exact sub_pos.mpr (Real.rpow_lt_one p.le p1 (by positivity))
    | succ k => exact div_pos (mul_pos (Real.rpow_pos_of_pos p _)
        (joePoly_pos hs k (div_pos (Real.exp_pos _) p))) h0
  · simp only [joe]
    have c : ContinuousOn (fun t : ℝ => (1 - Real.exp (-t)) ^ (1 / θ)) (Ici 0) :=
      ContinuousOn.rpow_const (by fun_prop) fun t _ => Or.inr (by positivity)
    exact continuousOn_const.sub c
  · obtain ⟨b0, b1⟩ := base u hu
    simp only [joe, neg_neg]
    rw [Real.exp_log (by linarith), sub_sub_cancel, ← Real.rpow_mul (by linarith [hu.2]),
      mul_one_div_cancel h0.ne', Real.rpow_one, sub_sub_cancel]
  · have := Real.rpow_lt_rpow (by linarith [hb.2]) (show 1 - b < 1 - a by linarith) h0
    exact neg_lt_neg (Real.log_lt_log (by linarith [(base a ha).2]) (by linarith))
  · obtain ⟨b0, b1⟩ := base u ⟨hu.1, hu.2.le⟩
    have x0 : 0 < 1 - u := by linarith [hu.2]
    have := ((((hasDerivAt_id u).const_sub 1).rpow_const (p := θ)
      (Or.inl x0.ne')).const_sub 1).log (by simp only [id]; linarith)
    refine this.fun_neg.congr_deriv ?_
    simp only [joe, id]
    ring
  · obtain ⟨b0, b1⟩ := base u ⟨hu.1, hu.2.le⟩
    exact div_pos (mul_pos h0 (Real.rpow_pos_of_pos (by linarith [hu.2]) _)) (by linarith)

/-- `x^θ` tends to 0 from above. -/
lemma rpow_to_zero' {x : ℝ} (h0 : 0 < x) (h1 : x < 1) :
    Tendsto (fun θ : ℝ => x ^ θ) atTop (𝓝[>] 0) :=
  tendsto_nhdsWithin_iff.mpr ⟨rpow_to_zero h0 h1,
    Eventually.of_forall fun _ => Real.rpow_pos_of_pos h0 _⟩

/-- The Joe runs to perfect dependence, with `γ u = 1 - u`. -/
theorem joe_runs : Runs joe (fun u => 1 - u) where
  good := (eventually_ge_atTop 1).mono fun _ => joe_good
  gpos u hu := by linarith [hu.2]
  ratio u hu := by
    have x0 : 0 < 1 - u := by linarith [hu.2]
    have x1 : 1 - u < 1 := by linarith [hu.1]
    have z := rpow_to_zero x0 x1
    have a := (((z.const_sub 1).inv₀ (by norm_num)).mul
      ((log_slope.comp (rpow_to_zero' x0 x1)).inv₀ one_ne_zero)).const_mul (1 - u)⁻¹
    simp only [sub_zero, inv_one, mul_one] at a
    refine a.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with θ h
    have b1 := Real.rpow_lt_one x0.le x1 h
    have b0 := Real.rpow_pos_of_pos x0 θ
    have l0 := le_neg_log b1
    simp only [joe, Function.comp]
    rw [Real.rpow_sub_one x0.ne']
    have : 1 - (1 - u) ^ θ ≠ 0 := by linarith
    have : Real.log (1 - (1 - u) ^ θ) ≠ 0 := by linarith
    have := h.ne'
    have := x0.ne'
    have := b0.ne'
    field_simp
  apart u w hu huw hw := by
    have hu1 := huw.trans_le hw
    have x0 : 0 < 1 - u := by linarith
    have x1 : 1 - u < 1 := by linarith
    rcases hw.eq_or_lt with rfl | hw1
    · refine ⟨1, one_pos, ?_⟩
      filter_upwards [eventually_ge_atTop 1] with θ h
      have := ((joe_good h).falls.nonneg ⟨hu, hu1.le⟩)
      rw [(joe_good h).falls.one]
      exact mul_nonneg (Real.exp_pos _).le this
    · have y0 : 0 < 1 - w := by linarith
      have lr : 0 < Real.log (1 - u) - Real.log (1 - w) :=
        sub_pos.mpr (Real.log_lt_log y0 (by linarith))
      refine ⟨(Real.log (1 - u) - Real.log (1 - w)) / 2, by positivity, ?_⟩
      filter_upwards [small_of_twice (C := 2) (half_pos lr), eventually_gt_atTop 0,
        (rpow_to_zero y0 (by linarith)).eventually_le_const (show (0 : ℝ) < 1 / 2 by norm_num)]
        with θ h1 h h2
      have e : (1 - w) ^ θ = Real.exp (-(2 * ((Real.log (1 - u) - Real.log (1 - w)) / 2) * θ))
          * (1 - u) ^ θ := by
        rw [Real.rpow_def_of_pos y0, Real.rpow_def_of_pos x0, ← Real.exp_add]
        congr 1; ring
      have pu := Real.rpow_pos_of_pos x0 θ
      have pw := Real.rpow_pos_of_pos y0 θ
      calc (joe θ).tau w ≤ 2 * (1 - w) ^ θ := neg_log_le pw.le h2
        _ = 2 * Real.exp (-(2 * ((Real.log (1 - u) - Real.log (1 - w)) / 2) * θ))
              * (1 - u) ^ θ := by rw [e]; ring
        _ ≤ Real.exp (-((Real.log (1 - u) - Real.log (1 - w)) / 2 * θ)) * (1 - u) ^ θ :=
            mul_le_mul_of_nonneg_right h1 pu.le
        _ ≤ _ := mul_le_mul_of_nonneg_left (le_neg_log (Real.rpow_lt_one x0.le x1 h))
            (Real.exp_pos _).le
  near u hu t ht := by
    have x0 : 0 < 1 - u := by linarith [hu.2]
    have x1 : 1 - u < 1 := by linarith [hu.1]
    have r := (power_slope t).comp (rpow_to_zero' x0 x1)
    have b := (exp_step (r.log ht.ne')).const_mul (-(1 - u))
    have e : -(1 - u) * Real.log t = -((1 - u) * Real.log t) := by ring
    rw [e] at b
    refine b.congr' ?_
    filter_upwards [eventually_gt_atTop 0, r.eventually_const_lt ht] with θ h pos
    have b1 := Real.rpow_lt_one x0.le x1 h
    have b0 := Real.rpow_pos_of_pos x0 θ
    simp only [Function.comp] at pos ⊢
    simp only [joe]
    have e1 : Real.exp (-(t * -Real.log (1 - (1 - u) ^ θ))) = (1 - (1 - u) ^ θ) ^ t := by
      rw [Real.rpow_def_of_pos (x := 1 - (1 - u) ^ θ) (by linarith)]; congr 1; ring
    have e2 : 1 - (1 - (1 - u) ^ θ) ^ t
        = (1 - u) ^ θ * ((1 - (1 - (1 - u) ^ θ) ^ t) / (1 - u) ^ θ) := by
      rw [mul_div_cancel₀ _ b0.ne']
    rw [e1, e2, Real.mul_rpow b0.le pos.le, ← Real.rpow_mul x0.le, mul_one_div_cancel h.ne',
      Real.rpow_one, Real.rpow_def_of_pos pos, mul_div_cancel₀ _ b0.ne', mul_one_div]
    ring

/-! ## Frank -/

/-- `psi t = -(1/θ) log (1 - (1 - e^(-θ)) e^(-t))`. -/
noncomputable def frank (θ : ℝ) : Gen where
  D k t := match k with
    | 0 => -Real.log (1 - (1 - Real.exp (-θ)) * Real.exp (-t)) / θ
    | k + 1 => (joePoly 0 k).eval ((1 - Real.exp (-θ)) * Real.exp (-t)
        / (1 - (1 - Real.exp (-θ)) * Real.exp (-t))) / θ
  tau u := -Real.log ((1 - Real.exp (-(θ * u))) / (1 - Real.exp (-θ)))
  g u := θ * Real.exp (-(θ * u)) / (1 - Real.exp (-(θ * u)))

lemma frank_good {θ : ℝ} (h : 0 < θ) : (frank θ).Good := by
  have G0 : 0 < 1 - Real.exp (-θ) := by linarith [exp_below_one (neg_lt_zero.mpr h)]
  have G1 : 1 - Real.exp (-θ) < 1 := by linarith [Real.exp_pos (-θ)]
  have pl : ∀ t ≥ (0 : ℝ), (1 - Real.exp (-θ)) * Real.exp (-t) < 1 := fun t ht => by
    have := Real.exp_le_one_iff.mpr (neg_nonpos.mpr ht)
    nlinarith [Real.exp_pos (-t)]
  have gu : ∀ u > (0 : ℝ), 0 < 1 - Real.exp (-(θ * u)) := fun u hu => by
    linarith [exp_below_one (neg_lt_zero.mpr (mul_pos h hu))]
  refine
  { chain := fun k t ht => ?_
    pos := fun k t ht => ?_
    zero := by
      simp only [frank, neg_zero, Real.exp_zero, mul_one, sub_sub_cancel, Real.log_exp, neg_neg]
      exact div_self h.ne'
    cont := ?_
    inv := fun u hu => ?_
    falls := ⟨by simp only [frank, mul_one, div_self G0.ne', Real.log_one, neg_zero],
      fun a ha b hb hab => ?_⟩
    slope := fun u hu => ?_
    gpos := fun u hu => ?_ }
  · have e1 := pl t ht.le
    have p : 0 < 1 - (1 - Real.exp (-θ)) * Real.exp (-t) := by linarith
    have dz := odds_slope e1
    cases k with
    | zero =>
      have dp : HasDerivAt (fun t => 1 - (1 - Real.exp (-θ)) * Real.exp (-t))
          ((1 - Real.exp (-θ)) * Real.exp (-t)) t := by
        simpa using (((hasDerivAt_id t).neg.exp).const_mul (1 - Real.exp (-θ))).const_sub 1
      refine ((dp.log p.ne').fun_neg.div_const θ).congr_deriv ?_
      simp only [frank, joePoly, eval_X]
      ring
    | succ k =>
      refine ((((joePoly 0 k).hasDerivAt _).comp t dz).div_const θ).congr_deriv ?_
      simp only [frank, joePoly, eval_sub, eval_mul, eval_add, eval_C, eval_X, eval_one]
      ring
  · have e1 := pl t ht.le
    have p : 0 < 1 - (1 - Real.exp (-θ)) * Real.exp (-t) := by linarith
    have q : 0 < (1 - Real.exp (-θ)) * Real.exp (-t) := mul_pos G0 (Real.exp_pos _)
    cases k with
    | zero => exact div_pos (neg_pos.mpr (Real.log_neg p (by linarith))) h
    | succ k => exact div_pos (joePoly_pos zero_le_one k (div_pos q p)) h
  · have : ContinuousOn (fun t : ℝ => 1 - (1 - Real.exp (-θ)) * Real.exp (-t)) (Ici 0) := by
      fun_prop
    exact (this.log fun t ht => by linarith [pl t ht]).neg.div_const θ
  · have g0 := gu u hu.1
    simp only [frank, neg_neg]
    rw [Real.exp_log (div_pos g0 G0), mul_div_cancel₀ _ G0.ne', sub_sub_cancel, Real.log_exp,
      neg_neg, mul_div_cancel_left₀ _ h.ne']
  · have := Real.exp_lt_exp.mpr (neg_lt_neg (mul_lt_mul_of_pos_left hab h))
    exact neg_lt_neg (Real.log_lt_log (div_pos (gu a ha.1) G0)
      (div_lt_div_of_pos_right (by linarith) G0))
  · have g0 := gu u hu.1
    have d : HasDerivAt (fun u => (1 - Real.exp (-(θ * u))) / (1 - Real.exp (-θ)))
        (θ * Real.exp (-(θ * u)) / (1 - Real.exp (-θ))) u := by
      have := ((((hasDerivAt_id u).const_mul θ).fun_neg.exp).const_sub 1).div_const
        (1 - Real.exp (-θ))
      refine this.congr_deriv ?_
      simp only [id]; ring
    refine (d.log (div_pos g0 G0).ne').fun_neg.congr_deriv ?_
    simp only [frank]
    have := g0.ne'
    have := G0.ne'
    field_simp
  · exact div_pos (mul_pos h (Real.exp_pos _)) (gu u hu.1)

/-- `v = (y - E) / (1 - E)` with `y = e^(-θ u)`, `E = e^(-θ)`: `1 - v` is `(1 - y) / (1 - E)`, and
`v` tends to 0 from above as `y` does. -/
lemma frank_v {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) :
    Tendsto (fun θ : ℝ => (Real.exp (-(θ * u)) - Real.exp (-θ)) / (1 - Real.exp (-θ)))
      atTop (𝓝[>] 0) ∧
    Tendsto (fun θ : ℝ => (Real.exp (-(θ * u)) - Real.exp (-θ)) / (1 - Real.exp (-θ))
      / Real.exp (-(θ * u))) atTop (𝓝 1) := by
  have E : Tendsto (fun θ : ℝ => Real.exp (-θ)) atTop (𝓝 0) :=
    Real.tendsto_exp_neg_atTop_nhds_zero
  have y : Tendsto (fun θ : ℝ => Real.exp (-(θ * u))) atTop (𝓝 0) :=
    E.comp (tendsto_id.atTop_mul_const hu.1)
  have q : Tendsto (fun θ : ℝ => Real.exp (-(θ * (1 - u)))) atTop (𝓝 0) :=
    E.comp (tendsto_id.atTop_mul_const (by linarith [hu.2]))
  constructor
  · refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
    · have := (y.sub E).div (E.const_sub 1) (by norm_num)
      simp only [sub_zero, zero_div] at this
      exact this
    · filter_upwards [eventually_gt_atTop 0] with θ h
      have a := Real.exp_lt_exp.mpr (show -θ < -(θ * u) by nlinarith [hu.2])
      have b := exp_below_one (neg_lt_zero.mpr h)
      exact div_pos (sub_pos.mpr a) (sub_pos.mpr b)
  · have := (q.const_sub 1).div (E.const_sub 1) (by norm_num)
    simp only [sub_zero, div_one] at this
    refine this.congr fun θ => ?_
    have e : Real.exp (-θ) = Real.exp (-(θ * (1 - u))) * Real.exp (-(θ * u)) := by
      rw [← Real.exp_add]; ring_nf
    have p := (Real.exp_pos (-(θ * u))).ne'
    have r : (Real.exp (-(θ * u)) - Real.exp (-θ)) / Real.exp (-(θ * u))
        = 1 - Real.exp (-(θ * (1 - u))) := by
      rw [e, sub_div, div_self p, mul_div_cancel_right₀ _ p]
    simp only [Pi.div_apply]
    rw [div_right_comm, r]

lemma frank_tau {θ u : ℝ} (h : 0 < θ) : (frank θ).tau u
    = -Real.log (1 - (Real.exp (-(θ * u)) - Real.exp (-θ)) / (1 - Real.exp (-θ))) := by
  have G0 : 1 - Real.exp (-θ) ≠ 0 := by linarith [exp_below_one (neg_lt_zero.mpr h)]
  simp only [frank]
  congr 2
  field_simp
  ring

/-- The Frank runs to perfect dependence, with `γ u = 1`. -/
theorem frank_runs : Runs frank (fun _ => 1) where
  good := (eventually_gt_atTop 0).mono fun _ => frank_good
  gpos _ _ := one_pos
  ratio u hu := by
    obtain ⟨v0, v1⟩ := frank_v hu
    have y : Tendsto (fun θ : ℝ => Real.exp (-(θ * u))) atTop (𝓝 0) :=
      Real.tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const hu.1)
    have a := ((y.const_sub 1).inv₀ (by norm_num)).mul (((log_slope.comp v0).mul v1).inv₀
      (by norm_num))
    simp only [sub_zero, inv_one, mul_one] at a ⊢
    refine a.congr' ?_
    filter_upwards [eventually_gt_atTop 0, v0.eventually self_mem_nhdsWithin] with θ h hv
    have hv : 0 < (Real.exp (-(θ * u)) - Real.exp (-θ)) / (1 - Real.exp (-θ)) := hv
    have t0 := (frank_good h).falls.pos hu
    rw [frank_tau h] at t0 ⊢
    simp only [frank, Function.comp]
    set v := (Real.exp (-(θ * u)) - Real.exp (-θ)) / (1 - Real.exp (-θ))
    have := h.ne'
    have := hv.ne'
    have := (Real.exp_pos (-(θ * u))).ne'
    have : Real.log (1 - v) ≠ 0 := by linarith
    have : 1 - Real.exp (-(θ * u)) ≠ 0 := by
      linarith [exp_below_one (neg_lt_zero.mpr (mul_pos h hu.1))]
    field_simp
  apart u w hu huw hw := by
    have hu1 := huw.trans_le hw
    rcases hw.eq_or_lt with rfl | hw1
    · refine ⟨1, one_pos, ?_⟩
      filter_upwards [eventually_gt_atTop 0] with θ h
      have := ((frank_good h).falls.nonneg ⟨hu, hu1.le⟩)
      rw [(frank_good h).falls.one]
      exact mul_nonneg (Real.exp_pos _).le this
    · have hw' : w ∈ Ioo (0 : ℝ) 1 := ⟨hu.trans huw, hw1⟩
      obtain ⟨v0, v1⟩ := frank_v ⟨hu, hu1⟩
      obtain ⟨w0, w1⟩ := frank_v hw'
      refine ⟨(w - u) / 2, by linarith, ?_⟩
      filter_upwards [small_of_twice (C := 8) (show 0 < (w - u) / 2 by linarith),
        eventually_gt_atTop 0, v0.eventually self_mem_nhdsWithin,
        (v0.mono_right nhdsWithin_le_nhds).eventually_lt_const one_pos,
        w0.eventually self_mem_nhdsWithin,
        (w0.mono_right nhdsWithin_le_nhds).eventually_le_const (show (0 : ℝ) < 1 / 2 by norm_num),
        v1.eventually_const_le (show (1 : ℝ) / 2 < 1 by norm_num),
        w1.eventually_le_const (show (1 : ℝ) < 2 by norm_num)] with θ h1 h a1 a2 b1 b2 c1 c2
      rw [frank_tau h, frank_tau h]
      set v := (Real.exp (-(θ * u)) - Real.exp (-θ)) / (1 - Real.exp (-θ))
      set v' := (Real.exp (-(θ * w)) - Real.exp (-θ)) / (1 - Real.exp (-θ))
      have pu := Real.exp_pos (-(θ * u))
      have pw := Real.exp_pos (-(θ * w))
      rw [le_div_iff₀ pu] at c1
      rw [div_le_iff₀ pw] at c2
      have e : Real.exp (-(θ * w)) = Real.exp (-(2 * ((w - u) / 2) * θ)) * Real.exp (-(θ * u)) := by
        rw [← Real.exp_add]; ring_nf
      have b1' : 0 < v' := b1
      calc -Real.log (1 - v') ≤ 2 * v' := neg_log_le b1'.le b2
        _ ≤ 8 * Real.exp (-(2 * ((w - u) / 2) * θ)) * (1 / 2 * Real.exp (-(θ * u))) := by
            rw [e] at c2; linarith
        _ ≤ Real.exp (-((w - u) / 2 * θ)) * v :=
            mul_le_mul h1 c1 (by positivity) (Real.exp_pos _).le
        _ ≤ _ := mul_le_mul_of_nonneg_left (le_neg_log a2) (Real.exp_pos _).le
  near u hu t ht := by
    obtain ⟨v0, v1⟩ := frank_v hu
    have q : Tendsto (fun θ : ℝ => Real.exp (-(θ * (1 - u)))) atTop (𝓝 0) :=
      Real.tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const (by linarith [hu.2]))
    have vt : Tendsto (fun θ : ℝ => (1 - (Real.exp (-(θ * u)) - Real.exp (-θ))
        / (1 - Real.exp (-θ))) ^ t) atTop (𝓝 1) := by
      have := ((v0.mono_right nhdsWithin_le_nhds).const_sub 1).rpow_const (p := t)
        (Or.inl (by norm_num))
      simpa using this
    have r := (((power_slope t).comp v0).mul v1).add (q.mul vt)
    simp only [mul_one, zero_mul, add_zero] at r
    have b := (r.log ht.ne').neg
    simp only [one_mul]
    refine b.congr' ?_
    filter_upwards [eventually_gt_atTop 0, r.eventually_const_lt ht,
      v0.eventually self_mem_nhdsWithin,
      (v0.mono_right nhdsWithin_le_nhds).eventually_lt_const one_pos] with θ h pos a1 a2
    rw [frank_tau h]
    simp only [Function.comp] at pos ⊢
    simp only [frank]
    have a1' : 0 < (Real.exp (-(θ * u)) - Real.exp (-θ)) / (1 - Real.exp (-θ)) := a1
    set v := (Real.exp (-(θ * u)) - Real.exp (-θ)) / (1 - Real.exp (-θ)) with hv
    have y0 := Real.exp_pos (-(θ * u))
    have e1 : Real.exp (-(t * -Real.log (1 - v))) = (1 - v) ^ t := by
      rw [Real.rpow_def_of_pos (by linarith)]; congr 1; ring
    have e : Real.exp (-θ) = Real.exp (-(θ * (1 - u))) * Real.exp (-(θ * u)) := by
      rw [← Real.exp_add]; ring_nf
    have e2 : 1 - (1 - Real.exp (-θ)) * (1 - v) ^ t = Real.exp (-(θ * u))
        * ((1 - (1 - v) ^ t) / v * (v / Real.exp (-(θ * u)))
          + Real.exp (-(θ * (1 - u))) * (1 - v) ^ t) := by
      rw [e]
      have := a1'.ne'
      have := y0.ne'
      field_simp
      ring
    rw [e1, e2, Real.log_mul y0.ne' pos.ne', Real.log_exp]
    have := h.ne'
    field_simp
    ring

end Surpyval.CopulasRows

#print axioms Surpyval.CopulasRows.joe_runs
#print axioms Surpyval.CopulasRows.frank_runs
