import SurpyvalProofs.NormalDirectAnyMoment

/-!
# A normal law in a window, in `k = 1 / σ²` and `h = μ / σ²`

What `docs/proofs/normal_direct_any.rst` says of `A(θ) = log ∫ exp (h y - k y² / 2) dy` over a window: its slopes along a direction are the mean, the variance and the third central moment of `T = d_h y - d_k y² / 2`. Here `θ 0` is `k` and `θ 1` is `h`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.NormalDirectAnyWindow

open NormalDirectAnyMoment

/-- The window from `l` to `r`; either can be without an end. -/
def win (l r : EReal) : Set ℝ := {y | l < y ∧ (y : EReal) < r}

lemma win_open (l r : EReal) : IsOpen (win l r) :=
  (isOpen_Ioi.preimage continuous_coe_real_ereal).inter (isOpen_Iio.preimage continuous_coe_real_ereal)

lemma win_convex (l r : EReal) : Convex ℝ (win l r) :=
  Set.OrdConnected.convex ⟨fun _ hx _ hy _ hz => ⟨hx.1.trans_le (EReal.coe_le_coe_iff.2 hz.1), (EReal.coe_le_coe_iff.2 hz.2).trans_lt hy.2⟩⟩

lemma win_nonempty {l r : EReal} (h : l < r) : (win l r).Nonempty := EReal.lt_iff_exists_real_btwn.1 h

/-- `h y - k y² / 2`. -/
noncomputable def ex (θ : Fin 2 → ℝ) (y : ℝ) : ℝ := θ 1 * y - θ 0 * y ^ 2 / 2

/-- The integral of `y^j exp (h y - k y² / 2)` over the window. -/
noncomputable def mom (l r : EReal) (j : ℕ) (θ : Fin 2 → ℝ) : ℝ := ∫ y in win l r, y ^ j * exp (ex θ y)

lemma continuous_ex (θ : Fin 2 → ℝ) : Continuous (ex θ) := by unfold ex; fun_prop

/-- Any power of `|y|` times `exp (H |y| - c y²)` is at most a number times `exp (-(c / 2) y²)`. -/
lemma pow_bound (j : ℕ) {H c : ℝ} (hc : 0 < c) : ∃ C, 0 ≤ C ∧ ∀ y : ℝ, |y| ^ j * exp (H * |y| - c * y ^ 2) ≤ C * exp (-(c / 2) * y ^ 2) := by
  refine ⟨j.factorial * exp ((H + 1) ^ 2 / (2 * c)), by positivity, fun y => ?_⟩
  have a := Real.pow_div_factorial_le_exp |y| (abs_nonneg y) j
  rw [div_le_iff₀ (by positivity)] at a
  calc |y| ^ j * exp (H * |y| - c * y ^ 2) ≤ exp |y| * j.factorial * exp (H * |y| - c * y ^ 2) := mul_le_mul_of_nonneg_right a (exp_pos _).le
    _ = j.factorial * exp ((H + 1) * |y| - c * y ^ 2) := by rw [show (H + 1) * |y| - c * y ^ 2 = |y| + (H * |y| - c * y ^ 2) by ring, exp_add]; ring
    _ ≤ j.factorial * exp ((H + 1) ^ 2 / (2 * c) + -(c / 2) * y ^ 2) := by
      refine mul_le_mul_of_nonneg_left (exp_le_exp.2 ?_) (by positivity)
      have : 0 ≤ (H + 1 - c * |y|) ^ 2 / (2 * c) := by positivity
      have e : (H + 1 - c * |y|) ^ 2 / (2 * c) = (H + 1) ^ 2 / (2 * c) - (H + 1) * |y| + c / 2 * y ^ 2 := by rw [← sq_abs y]; field_simp; ring
      linarith
    _ = _ := by rw [exp_add]; ring

lemma ex_le {θ : Fin 2 → ℝ} {H c : ℝ} (h1 : |θ 1| ≤ H) (h0 : 2 * c ≤ θ 0) (y : ℝ) : ex θ y ≤ H * |y| - c * y ^ 2 := by
  have a : θ 1 * y ≤ H * |y| := (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_right h1 (abs_nonneg y))
  have := mul_le_mul_of_nonneg_right h0 (sq_nonneg y)
  unfold ex; linarith

lemma mom_int (l r : EReal) (j : ℕ) {θ : Fin 2 → ℝ} (hk : 0 < θ 0) : IntegrableOn (fun y => y ^ j * exp (ex θ y)) (win l r) := by
  obtain ⟨C, -, hC⟩ := pow_bound j (H := |θ 1|) (c := θ 0 / 2) (by positivity)
  refine Integrable.integrableOn ?_
  refine ((integrable_exp_neg_mul_sq (b := θ 0 / 2 / 2) (by positivity)).const_mul C).mono' ((continuous_pow j).mul (continuous_ex θ).rexp).aestronglyMeasurable (Eventually.of_forall fun y => ?_)
  rw [norm_mul, norm_pow, Real.norm_eq_abs, Real.norm_of_nonneg (exp_pos _).le]
  exact (mul_le_mul_of_nonneg_left (exp_le_exp.2 (ex_le le_rfl (by linarith) y)) (by positivity)).trans (hC y)

/-- The two unknowns, as linear functions. -/
noncomputable abbrev pr (i : Fin 2) : (Fin 2 → ℝ) →L[ℝ] ℝ := ContinuousLinearMap.proj i

/-- The slopes of the integrals in `θ`. -/
lemma mom_deriv (l r : EReal) (j : ℕ) {θ : Fin 2 → ℝ} (hk : 0 < θ 0) :
    HasFDerivAt (mom l r j) (mom l r (j + 1) θ • pr 1 - (mom l r (j + 2) θ / 2) • pr 0) θ := by
  set F' : (Fin 2 → ℝ) → ℝ → (Fin 2 → ℝ) →L[ℝ] ℝ := fun x y => (y ^ (j + 1) * exp (ex x y)) • pr 1 - (y ^ (j + 2) * exp (ex x y) / 2) • pr 0 with hF'
  obtain ⟨C1, hC1, b1⟩ := pow_bound (j + 1) (H := |θ 1| + 1) (c := θ 0 / 4) (by positivity)
  obtain ⟨C2, hC2, b2⟩ := pow_bound (j + 2) (H := |θ 1| + 1) (c := θ 0 / 4) (by positivity)
  have ε0 : 0 < min 1 (θ 0 / 2) := lt_min one_pos (by positivity)
  have near : ∀ x ∈ Metric.ball θ (min 1 (θ 0 / 2)), |x 1| ≤ |θ 1| + 1 ∧ 2 * (θ 0 / 4) ≤ x 0 := fun x hx => by
    rw [mem_ball_iff_norm] at hx
    have a := (norm_le_pi_norm (x - θ) 1).trans (hx.le.trans (min_le_left _ _))
    have b := (norm_le_pi_norm (x - θ) 0).trans (hx.le.trans (min_le_right _ _))
    rw [Pi.sub_apply, Real.norm_eq_abs] at a b
    constructor
    · have := abs_sub_abs_le_abs_sub (x 1) (θ 1); linarith
    · linarith [(abs_le.1 b).1]
  have norm_pr : ∀ i, ‖pr i‖ ≤ 1 := fun i => ContinuousLinearMap.opNorm_le_bound _ zero_le_one fun x => by rw [one_mul]; exact norm_le_pi_norm x i
  have key := hasFDerivAt_integral_of_dominated_of_fderiv_le (μ := volume.restrict (win l r)) (F := fun x y => y ^ j * exp (ex x y)) (F' := F') (x₀ := θ) (s := Metric.ball θ (min 1 (θ 0 / 2)))
    (bound := fun y => C1 * exp (-(θ 0 / 4 / 2) * y ^ 2) + C2 * exp (-(θ 0 / 4 / 2) * y ^ 2)) (Metric.ball_mem_nhds _ ε0)
    (Eventually.of_forall fun x => ((continuous_pow j).mul (continuous_ex x).rexp).aestronglyMeasurable) (mom_int l r j hk)
    (by
      have c1 : Continuous fun y : ℝ => y ^ (j + 1) * exp (ex θ y) := (continuous_pow _).mul (continuous_ex θ).rexp
      have c2 : Continuous fun y : ℝ => y ^ (j + 2) * exp (ex θ y) / 2 := ((continuous_pow _).mul (continuous_ex θ).rexp).div_const 2
      exact ((c1.smul continuous_const).sub (c2.smul continuous_const)).aestronglyMeasurable)
    (Eventually.of_forall fun y x hx => by
      obtain ⟨h1, h0⟩ := near x hx
      have e := exp_le_exp.2 (ex_le h1 h0 y)
      have t1 : ‖(y ^ (j + 1) * exp (ex x y)) • pr 1‖ ≤ C1 * exp (-(θ 0 / 4 / 2) * y ^ 2) := by
        rw [norm_smul, norm_mul, norm_pow, Real.norm_eq_abs, Real.norm_of_nonneg (exp_pos _).le]
        calc |y| ^ (j + 1) * exp (ex x y) * ‖pr 1‖ ≤ |y| ^ (j + 1) * exp (ex x y) * 1 := mul_le_mul_of_nonneg_left (norm_pr 1) (by positivity)
          _ ≤ |y| ^ (j + 1) * exp ((|θ 1| + 1) * |y| - θ 0 / 4 * y ^ 2) := by rw [mul_one]; exact mul_le_mul_of_nonneg_left e (by positivity)
          _ ≤ _ := b1 y
      have t2 : ‖(y ^ (j + 2) * exp (ex x y) / 2) • pr 0‖ ≤ C2 * exp (-(θ 0 / 4 / 2) * y ^ 2) := by
        rw [norm_smul, norm_div, norm_mul, norm_pow, Real.norm_eq_abs, Real.norm_of_nonneg (exp_pos _).le, Real.norm_of_nonneg zero_le_two]
        calc |y| ^ (j + 2) * exp (ex x y) / 2 * ‖pr 0‖ ≤ |y| ^ (j + 2) * exp (ex x y) / 2 * 1 := mul_le_mul_of_nonneg_left (norm_pr 0) (by positivity)
          _ ≤ |y| ^ (j + 2) * exp (ex x y) := by rw [mul_one]; exact half_le_self (by positivity)
          _ ≤ |y| ^ (j + 2) * exp ((|θ 1| + 1) * |y| - θ 0 / 4 * y ^ 2) := mul_le_mul_of_nonneg_left e (by positivity)
          _ ≤ _ := b2 y
      exact (norm_sub_le _ _).trans (add_le_add t1 t2))
    (by
      have i := integrable_exp_neg_mul_sq (b := θ 0 / 4 / 2) (by positivity)
      exact ((i.const_mul C1).add (i.const_mul C2)).integrableOn)
    (Eventually.of_forall fun y x _ => by
      have p : ∀ i, HasFDerivAt (fun x : Fin 2 → ℝ => x i) (pr i) x := fun i => (pr i).hasFDerivAt
      have d : HasFDerivAt (fun x => ex x y) (y • pr 1 - (y ^ 2 / 2) • pr 0) x := by
        have := ((p 1).mul_const y).sub (((p 0).mul_const (y ^ 2)).mul_const (1 / 2))
        refine (this.congr_of_eventuallyEq (Eventually.of_forall fun x => ?_)).congr_fderiv ?_
        · simp only [ex, Pi.sub_apply]; ring
        · ext v; simp; ring
      refine ((d.exp).const_mul (y ^ j)).congr_fderiv ?_
      ext v; simp [hF']; ring)
  refine key.congr_fderiv ?_
  have i1 := (mom_int l r (j + 1) hk).smul_const (pr 1)
  have i2 := ((mom_int l r (j + 2) hk).div_const 2).smul_const (pr 0)
  simp only [hF']
  rw [integral_sub i1 i2, integral_smul_const, integral_smul_const, integral_div]
  rfl

lemma mom_cont {l r : EReal} (j : ℕ) {θ : Fin 2 → ℝ} (hk : 0 < θ 0) : ContinuousAt (mom l r j) θ := (mom_deriv l r j hk).continuousAt

lemma mom_smooth (l r : EReal) (j : ℕ) {θ : Fin 2 → ℝ} (hk : 0 < θ 0) : ContDiffAt ℝ 1 (mom l r j) θ := by
  have op : IsOpen {x : Fin 2 → ℝ | 0 < x 0} := isOpen_lt continuous_const (continuous_apply 0)
  refine contDiffAt_one_iff.2 ⟨fun θ => mom l r (j + 1) θ • pr 1 - (mom l r (j + 2) θ / 2) • pr 0, {x | 0 < x 0}, op.mem_nhds hk, fun x hx => ?_, fun x hx => mom_deriv l r j hx⟩
  exact (((mom_cont (j + 1) hx).smul continuousAt_const).sub (((mom_cont (j + 2) hx).div_const 2).smul continuousAt_const)).continuousWithinAt

lemma mom_zero_pos {l r : EReal} (h : l < r) {θ : Fin 2 → ℝ} (hk : 0 < θ 0) : 0 < mom l r 0 θ := by
  have i := mom_int l r 0 hk
  simp only [pow_zero, one_mul] at i
  have e : mom l r 0 θ = ∫ y in win l r, exp (ex θ y) := by simp only [mom, pow_zero, one_mul]
  rw [e, setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall fun y => (exp_pos _).le) i]
  have : Function.support (fun y => exp (ex θ y)) ∩ win l r = win l r := inter_eq_right.2 fun y _ => (exp_pos _).ne'
  rw [this]
  exact (win_open l r).measure_pos _ (win_nonempty h)

/-! ## Along a direction -/

/-- `T = d_h y - d_k y² / 2`. -/
noncomputable def along (d : Fin 2 → ℝ) (y : ℝ) : ℝ := d 1 * y - d 0 * y ^ 2 / 2

/-- The integrals of `T`, `T²` and `T³`. -/
noncomputable def on1 (l r : EReal) (d θ : Fin 2 → ℝ) : ℝ := d 1 * mom l r 1 θ - d 0 / 2 * mom l r 2 θ
noncomputable def on2 (l r : EReal) (d θ : Fin 2 → ℝ) : ℝ := d 1 ^ 2 * mom l r 2 θ - d 1 * d 0 * mom l r 3 θ + d 0 ^ 2 / 4 * mom l r 4 θ
noncomputable def on3 (l r : EReal) (d θ : Fin 2 → ℝ) : ℝ :=
  d 1 ^ 3 * mom l r 3 θ - 3 / 2 * d 1 ^ 2 * d 0 * mom l r 4 θ + 3 / 4 * d 1 * d 0 ^ 2 * mom l r 5 θ - d 0 ^ 3 / 8 * mom l r 6 θ

section Line

variable {l r : EReal} {d θ : Fin 2 → ℝ}

/-- The slope of an integral along `d`. -/
lemma mom_line (j : ℕ) (hk : 0 < θ 0) : HasDerivAt (fun t : ℝ => mom l r j (θ + t • d)) (d 1 * mom l r (j + 1) θ - d 0 / 2 * mom l r (j + 2) θ) 0 := by
  have a : HasDerivAt (fun t : ℝ => θ + t • d) d 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const d).const_add θ
  have b : HasFDerivAt (mom l r j) (mom l r (j + 1) θ • pr 1 - (mom l r (j + 2) θ / 2) • pr 0) (θ + (0 : ℝ) • d) := by rw [zero_smul, add_zero]; exact mom_deriv l r j hk
  refine (b.comp_hasDerivAt (0 : ℝ) a).congr_deriv ?_
  simp; ring

lemma on1_line (hk : 0 < θ 0) : HasDerivAt (fun t : ℝ => on1 l r d (θ + t • d)) (on2 l r d θ) 0 := by
  refine (((mom_line 1 hk).const_mul (d 1)).sub ((mom_line 2 hk).const_mul (d 0 / 2))).congr_deriv ?_
  rw [on2]; ring

lemma on2_line (hk : 0 < θ 0) : HasDerivAt (fun t : ℝ => on2 l r d (θ + t • d)) (on3 l r d θ) 0 := by
  refine ((((mom_line 2 hk).const_mul (d 1 ^ 2)).sub ((mom_line 3 hk).const_mul (d 1 * d 0))).add ((mom_line 4 hk).const_mul (d 0 ^ 2 / 4))).congr_deriv ?_
  rw [on3]; ring

/-- The variance of `T`, and its third central moment, by the integrals. -/
noncomputable def var (l r : EReal) (d θ : Fin 2 → ℝ) : ℝ := on2 l r d θ / mom l r 0 θ - (on1 l r d θ / mom l r 0 θ) ^ 2
noncomputable def cum (l r : EReal) (d θ : Fin 2 → ℝ) : ℝ :=
  on3 l r d θ / mom l r 0 θ - 3 * (on1 l r d θ / mom l r 0 θ) * (on2 l r d θ / mom l r 0 θ) + 2 * (on1 l r d θ / mom l r 0 θ) ^ 3

/-- The first slope of `A` along `d` is the mean of `T`, the second its variance and the third its third central moment. -/
theorem window_slopes (h : l < r) (hk : 0 < θ 0) :
    HasDerivAt (fun t : ℝ => log (mom l r 0 (θ + t • d))) (on1 l r d θ / mom l r 0 θ) 0 ∧ HasDerivAt (fun t : ℝ => on1 l r d (θ + t • d) / mom l r 0 (θ + t • d)) (var l r d θ) 0 ∧
      HasDerivAt (fun t : ℝ => var l r d (θ + t • d)) (cum l r d θ) 0 := by
  have z0 : θ + (0 : ℝ) • d = θ := by rw [zero_smul, add_zero]
  have p := (mom_zero_pos h hk).ne'
  have p' : mom l r 0 (θ + (0 : ℝ) • d) ≠ 0 := by rw [z0]; exact p
  have d0 : HasDerivAt (fun t : ℝ => mom l r 0 (θ + t • d)) (on1 l r d θ) 0 := mom_line 0 hk
  have d1 := on1_line (l := l) (r := r) (d := d) hk
  have d2 := on2_line (l := l) (r := r) (d := d) hk
  have q1 := d1.div d0 p'
  have q2 := d2.div d0 p'
  refine ⟨(d0.log p').congr_deriv (by rw [z0]), q1.congr_deriv ?_, (q2.sub (q1.pow 2)).congr_deriv ?_⟩
  · simp only [z0]; rw [var]; field_simp
  · simp only [z0, Pi.div_apply]; rw [cum]; push_cast; field_simp; ring

/-- The law in the window: its density is `exp (h y - k y²/2 - A)`. -/
noncomputable def lawEx (l r : EReal) (θ : Fin 2 → ℝ) (y : ℝ) : ℝ := ex θ y - log (mom l r 0 θ)

lemma exp_lawEx (h : l < r) (hk : 0 < θ 0) (y : ℝ) : exp (lawEx l r θ y) = exp (ex θ y) / mom l r 0 θ := by rw [lawEx, exp_sub, exp_log (mom_zero_pos h hk)]

lemma lawEx_concave (hk : 0 < θ 0) : ConcaveOn ℝ (win l r) (lawEx l r θ) := by
  refine ⟨win_convex l r, fun x _ y _ a b ha hb hab => ?_⟩
  obtain rfl : a = 1 - b := by linarith
  simp only [lawEx, ex, smul_eq_mul]
  have := mul_nonneg (mul_nonneg ha hb) (mul_nonneg hk.le (sq_nonneg (x - y)))
  nlinarith

lemma lawEx_one (h : l < r) (hk : 0 < θ 0) : ∫ y in win l r, exp (lawEx l r θ y) = 1 := by
  simp only [exp_lawEx h hk]
  rw [integral_div]
  have e : mom l r 0 θ = ∫ y in win l r, exp (ex θ y) := by simp only [mom, pow_zero, one_mul]
  rw [← e]; exact div_self (mom_zero_pos h hk).ne'

/-- The mean of a polynomial of degree 6 at most. -/
lemma poly_mean (h : l < r) (hk : 0 < θ 0) (c0 c1 c2 c3 c4 c5 c6 : ℝ) :
    IntegrableOn (fun y => (c0 + c1 * y + c2 * y ^ 2 + c3 * y ^ 3 + c4 * y ^ 4 + c5 * y ^ 5 + c6 * y ^ 6) * exp (lawEx l r θ y)) (win l r) ∧
      ∫ y in win l r, (c0 + c1 * y + c2 * y ^ 2 + c3 * y ^ 3 + c4 * y ^ 4 + c5 * y ^ 5 + c6 * y ^ 6) * exp (lawEx l r θ y) =
        (c0 * mom l r 0 θ + c1 * mom l r 1 θ + c2 * mom l r 2 θ + c3 * mom l r 3 θ + c4 * mom l r 4 θ + c5 * mom l r 5 θ + c6 * mom l r 6 θ) / mom l r 0 θ := by
  have i := fun j (c : ℝ) => ((mom_int l r j hk).const_mul c)
  have e : ∀ y, (c0 + c1 * y + c2 * y ^ 2 + c3 * y ^ 3 + c4 * y ^ 4 + c5 * y ^ 5 + c6 * y ^ 6) * exp (lawEx l r θ y) =
      (c0 * (y ^ 0 * exp (ex θ y)) + c1 * (y ^ 1 * exp (ex θ y)) + c2 * (y ^ 2 * exp (ex θ y)) + c3 * (y ^ 3 * exp (ex θ y)) + c4 * (y ^ 4 * exp (ex θ y)) + c5 * (y ^ 5 * exp (ex θ y)) + c6 * (y ^ 6 * exp (ex θ y))) / mom l r 0 θ :=
    fun y => by rw [exp_lawEx h hk]; ring
  simp only [e]
  have s1 := (i 0 c0).add (i 1 c1)
  have s2 := s1.add (i 2 c2)
  have s3 := s2.add (i 3 c3)
  have s4 := s3.add (i 4 c4)
  have s5 := s4.add (i 5 c5)
  refine ⟨(s5.add (i 6 c6)).div_const _, ?_⟩
  rw [integral_div]
  congr 1
  have t6 := integral_add s5 (i 6 c6)
  have t5 := integral_add s4 (i 5 c5)
  have t4 := integral_add s3 (i 4 c4)
  have t3 := integral_add s2 (i 3 c3)
  have t2 := integral_add s1 (i 2 c2)
  have t1 := integral_add (i 0 c0) (i 1 c1)
  simp only [Pi.add_apply] at t1 t2 t3 t4 t5 t6
  rw [t6, t5, t4, t3, t2, t1]
  simp only [integral_const_mul]
  rfl

/-- `var` is the variance of `T` in the window. -/
lemma var_eq (h : l < r) (hk : 0 < θ 0) :
    IntegrableOn (fun y => (-(on1 l r d θ / mom l r 0 θ) + d 1 * y + -(d 0 / 2) * y ^ 2) ^ 2 * exp (lawEx l r θ y)) (win l r) ∧
      var l r d θ = ∫ y in win l r, (-(on1 l r d θ / mom l r 0 θ) + d 1 * y + -(d 0 / 2) * y ^ 2) ^ 2 * exp (lawEx l r θ y) := by
  have p := (mom_zero_pos h hk).ne'
  set c := on1 l r d θ / mom l r 0 θ with hc
  have k := poly_mean h hk (c ^ 2) (-2 * c * d 1) (d 1 ^ 2 + c * d 0) (-(d 1 * d 0)) (d 0 ^ 2 / 4) 0 0
  have e : ∀ y : ℝ, c ^ 2 + -2 * c * d 1 * y + (d 1 ^ 2 + c * d 0) * y ^ 2 + -(d 1 * d 0) * y ^ 3 + d 0 ^ 2 / 4 * y ^ 4 + 0 * y ^ 5 + 0 * y ^ 6 = (-c + d 1 * y + -(d 0 / 2) * y ^ 2) ^ 2 := fun y => by ring
  simp only [e] at k
  refine ⟨k.1, ?_⟩
  rw [k.2, var, ← hc]
  have e1 : on1 l r d θ = c * mom l r 0 θ := by rw [hc]; field_simp
  have e2 : d 1 * mom l r 1 θ = c * mom l r 0 θ + d 0 / 2 * mom l r 2 θ := by rw [← e1, on1]; ring
  rw [on2, eq_div_iff p]
  field_simp
  linear_combination (8 * c) * e2

/-- And `cum` its third central moment. -/
lemma cum_central (h : l < r) (hk : 0 < θ 0) :
    IntegrableOn (fun y => (-(on1 l r d θ / mom l r 0 θ) + d 1 * y + -(d 0 / 2) * y ^ 2) ^ 3 * exp (lawEx l r θ y)) (win l r) ∧
      cum l r d θ = ∫ y in win l r, (-(on1 l r d θ / mom l r 0 θ) + d 1 * y + -(d 0 / 2) * y ^ 2) ^ 3 * exp (lawEx l r θ y) := by
  have p := (mom_zero_pos h hk).ne'
  set c := on1 l r d θ / mom l r 0 θ with hc
  have k := poly_mean h hk (-c ^ 3) (3 * c ^ 2 * d 1) (-3 * c * d 1 ^ 2 - 3 / 2 * c ^ 2 * d 0) (d 1 ^ 3 + 3 * c * d 1 * d 0) (-(3 / 2 * d 1 ^ 2 * d 0) - 3 / 4 * c * d 0 ^ 2) (3 / 4 * d 1 * d 0 ^ 2) (-(d 0 ^ 3 / 8))
  have e : ∀ y : ℝ, -c ^ 3 + 3 * c ^ 2 * d 1 * y + (-3 * c * d 1 ^ 2 - 3 / 2 * c ^ 2 * d 0) * y ^ 2 + (d 1 ^ 3 + 3 * c * d 1 * d 0) * y ^ 3 + (-(3 / 2 * d 1 ^ 2 * d 0) - 3 / 4 * c * d 0 ^ 2) * y ^ 4 + 3 / 4 * d 1 * d 0 ^ 2 * y ^ 5 + -(d 0 ^ 3 / 8) * y ^ 6 =
      (-c + d 1 * y + -(d 0 / 2) * y ^ 2) ^ 3 := fun y => by ring
  simp only [e] at k
  refine ⟨k.1, ?_⟩
  rw [k.2, cum, ← hc]
  have e1 : on1 l r d θ = c * mom l r 0 θ := by rw [hc]; field_simp
  have e2 : d 1 * mom l r 1 θ = c * mom l r 0 θ + d 0 / 2 * mom l r 2 θ := by rw [← e1, on1]; ring
  rw [on3, on2, eq_div_iff p]
  field_simp
  linear_combination (-192 * c ^ 2) * e2

/-- The variance is above 0 in every direction. -/
theorem window_var_pos (h : l < r) (hk : 0 < θ 0) (hd : d ≠ 0) : 0 < var l r d θ := by
  obtain ⟨i, e⟩ := var_eq (d := d) h hk
  set c := on1 l r d θ / mom l r 0 θ
  have nn : ∀ y, 0 ≤ (-c + d 1 * y + -(d 0 / 2) * y ^ 2) ^ 2 * exp (lawEx l r θ y) := fun y => mul_nonneg (sq_nonneg _) (exp_pos _).le
  rw [e, setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall nn) i]
  -- it is not 0 but at two places at most
  have op : IsOpen (Function.support (fun y => (-c + d 1 * y + -(d 0 / 2) * y ^ 2) ^ 2 * exp (lawEx l r θ y)) ∩ win l r) := by
    refine IsOpen.inter ?_ (win_open l r)
    have : Continuous fun y => (-c + d 1 * y + -(d 0 / 2) * y ^ 2) ^ 2 * exp (lawEx l r θ y) := by unfold lawEx ex; fun_prop
    exact this.isOpen_support
  refine op.measure_pos _ ?_
  by_contra hne
  have zero : ∀ y ∈ win l r, -c + d 1 * y + -(d 0 / 2) * y ^ 2 = 0 := fun y hy => by
    by_contra h0
    exact hne ⟨y, mul_ne_zero (pow_ne_zero 2 h0) (exp_pos _).ne', hy⟩
  obtain ⟨y, hy⟩ := win_nonempty h
  obtain ⟨ε, hε, hB⟩ := Metric.isOpen_iff.1 (win_open l r) y hy
  have m : ∀ s : ℝ, |s| < ε → y + s ∈ win l r := fun s hs => hB (by rw [Metric.mem_ball, Real.dist_eq, add_sub_cancel_left]; exact hs)
  have z1 := zero _ hy
  have z2 := zero _ (m (ε / 2) (by rw [abs_of_pos (by linarith)]; linarith))
  have z3 := zero _ (m (-(ε / 2)) (by rw [abs_neg, abs_of_pos (by linarith)]; linarith))
  have q0 : d 0 * ε ^ 2 = 0 := by linear_combination -4 * z2 - 4 * z3 + 8 * z1
  have d0 := (mul_eq_zero.1 q0).resolve_right (pow_pos hε 2).ne'
  rw [d0] at z1 z2
  have q1 : d 1 * ε = 0 := by linear_combination 2 * z2 - 2 * z1
  have d1 := (mul_eq_zero.1 q1).resolve_right hε.ne'
  exact hd (by funext i; fin_cases i <;> assumption)

/-- Lemma 1 of the page, of the law in a window: the third slope of `A` along any direction is at most 1620 times the 3/2 power of the second. -/
theorem window_third (h : l < r) (hk : 0 < θ 0) : |cum l r d θ| ≤ 1620 * √(var l r d θ) ^ 3 := by
  obtain ⟨i2, e2⟩ := var_eq (d := d) h hk
  obtain ⟨i3, e3⟩ := cum_central (d := d) h hk
  obtain ⟨-, k⟩ := third_from_second (lawEx_concave (l := l) (r := r) hk) (lawEx_one h hk) _ _ _ i2
  rw [e3, e2]
  refine le_trans ?_ k
  rw [← Real.norm_eq_abs]
  refine (norm_integral_le_integral_norm _).trans (le_of_eq ?_)
  refine integral_congr_ae (Eventually.of_forall fun y => ?_)
  simp only [norm_mul, norm_pow, Real.norm_eq_abs, abs_of_pos (exp_pos _)]

end Line

end Surpyval.NormalDirectAnyWindow

#print axioms Surpyval.NormalDirectAnyWindow.window_slopes
#print axioms Surpyval.NormalDirectAnyWindow.window_var_pos
#print axioms Surpyval.NormalDirectAnyWindow.window_third
