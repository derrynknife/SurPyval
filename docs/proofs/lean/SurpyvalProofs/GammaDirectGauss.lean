import Mathlib

/-!
# What a sum over Gauss's twelve places is off by

For Lemma 3 (i) of `docs/proofs/gamma_direct.rst`. `Rule` is what is used of the twelve places of Gauss and their weights on `[-1, 1]`: the weights are not below 0, the sum is the integral for polynomials up to the degree 23, and it is 0 for odd ones (the places lie
evenly about 0).

`gauss_error`: for an entire function that is at most `K` in size on the rectangle about the ellipse with the half axes `X = ℓ (ϱ + 1/ϱ) / 2`, `Y = ℓ (ϱ - 1/ϱ) / 2` about `v`, the sum on the piece from `v - ℓ` to `v + ℓ` is off by at most
`ℓ (64/15) K ϱ⁻²⁴ / (1 - ϱ⁻²)` (Trefethen 2013, Theorem 19.3).
-/

open Real Set Filter Topology MeasureTheory Polynomial

namespace Surpyval.GammaDirectGauss

/-- Twelve places on `[-1, 1]` and their weights, as Gauss's. -/
structure Rule where
  /-- the places -/
  at' : Fin 12 → ℝ
  /-- the weights -/
  w : Fin 12 → ℝ
  inside : ∀ i, |at' i| ≤ 1
  nonneg : ∀ i, 0 ≤ w i
  exact : ∀ p : ℝ[X], p.natDegree ≤ 23 → ∑ i, w i * p.eval (at' i) = ∫ x in (-1 : ℝ)..1, p.eval x
  odd : ∀ p : ℝ[X], (∀ x, p.eval (-x) = -p.eval x) → ∑ i, w i * p.eval (at' i) = 0

variable (G : Rule)

lemma Rule.total : ∑ i, G.w i = 2 := by
  have := G.exact 1 (by simp)
  norm_num at this; exact this

/-! ## The functional -/

local notation "𝕋" => AddCircle (2 * π)

noncomputable instance : Fact (0 < 2 * π) := ⟨two_pi_pos⟩

/-- The integral less the sum, of a function of the angle, `x = cos θ`, made even. -/
noncomputable def off (h : C(𝕋, ℂ)) : ℂ :=
  (∫ θ in (0 : ℝ)..π, (1 / 2 : ℂ) * (h (θ : 𝕋) + h ((-θ : ℝ) : 𝕋)) * (sin θ : ℂ)) - ∑ i, (G.w i : ℂ) * ((1 / 2 : ℂ) * (h (arccos (G.at' i) : 𝕋) + h ((-arccos (G.at' i) : ℝ) : 𝕋)))

lemma cont_part (h : C(𝕋, ℂ)) : Continuous fun θ : ℝ => (1 / 2 : ℂ) * (h (θ : 𝕋) + h ((-θ : ℝ) : 𝕋)) * (sin θ : ℂ) := by
  have c1 : Continuous fun θ : ℝ => h (θ : 𝕋) := h.continuous.comp (AddCircle.continuous_mk' _)
  have c2 : Continuous fun θ : ℝ => h ((-θ : ℝ) : 𝕋) := c1.comp continuous_neg
  have c3 : Continuous fun θ : ℝ => ((sin θ : ℝ) : ℂ) := Complex.continuous_ofReal.comp continuous_sin
  exact (continuous_const.mul (c1.add c2)).mul c3

/-- As a continuous linear map. -/
noncomputable def offL : C(𝕋, ℂ) →L[ℂ] ℂ := LinearMap.mkContinuous
  { toFun := off G
    map_add' := fun f g => by
      unfold off
      have e : (∫ θ in (0 : ℝ)..π, (1 / 2 : ℂ) * ((f + g) (θ : 𝕋) + (f + g) ((-θ : ℝ) : 𝕋)) * (sin θ : ℂ)) =
          (∫ θ in (0 : ℝ)..π, (1 / 2 : ℂ) * (f (θ : 𝕋) + f ((-θ : ℝ) : 𝕋)) * (sin θ : ℂ)) + ∫ θ in (0 : ℝ)..π, (1 / 2 : ℂ) * (g (θ : 𝕋) + g ((-θ : ℝ) : 𝕋)) * (sin θ : ℂ) := by
        rw [← intervalIntegral.integral_add ((cont_part f).intervalIntegrable _ _) ((cont_part g).intervalIntegrable _ _)]
        refine intervalIntegral.integral_congr fun θ _ => ?_
        simp only [ContinuousMap.add_apply]; ring
      rw [e, show (∑ i, (G.w i : ℂ) * ((1 / 2 : ℂ) * ((f + g) (arccos (G.at' i) : 𝕋) + (f + g) ((-arccos (G.at' i) : ℝ) : 𝕋)))) = (∑ i, (G.w i : ℂ) * ((1 / 2 : ℂ) * (f (arccos (G.at' i) : 𝕋) + f ((-arccos (G.at' i) : ℝ) : 𝕋)))) +
          ∑ i, (G.w i : ℂ) * ((1 / 2 : ℂ) * (g (arccos (G.at' i) : 𝕋) + g ((-arccos (G.at' i) : ℝ) : 𝕋))) by
        rw [← Finset.sum_add_distrib]; refine Finset.sum_congr rfl fun i _ => ?_; simp only [ContinuousMap.add_apply]; ring]
      ring
    map_smul' := fun c f => by
      unfold off
      have e : (∫ θ in (0 : ℝ)..π, (1 / 2 : ℂ) * ((c • f) (θ : 𝕋) + (c • f) ((-θ : ℝ) : 𝕋)) * (sin θ : ℂ)) = c * ∫ θ in (0 : ℝ)..π, (1 / 2 : ℂ) * (f (θ : 𝕋) + f ((-θ : ℝ) : 𝕋)) * (sin θ : ℂ) := by
        rw [← intervalIntegral.integral_const_mul]
        refine intervalIntegral.integral_congr fun θ _ => ?_
        simp only [ContinuousMap.smul_apply, smul_eq_mul]; ring
      rw [e, show (∑ i, (G.w i : ℂ) * ((1 / 2 : ℂ) * ((c • f) (arccos (G.at' i) : 𝕋) + (c • f) ((-arccos (G.at' i) : ℝ) : 𝕋)))) = c * ∑ i, (G.w i : ℂ) * ((1 / 2 : ℂ) * (f (arccos (G.at' i) : 𝕋) + f ((-arccos (G.at' i) : ℝ) : 𝕋))) by
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun i _ => ?_; simp only [ContinuousMap.smul_apply, smul_eq_mul]; ring]
      simp only [RingHom.id_apply, smul_eq_mul]; ring } (π + 2) fun h => by
    have half : ∀ θ : ℝ, ‖(1 / 2 : ℂ) * (h (θ : 𝕋) + h ((-θ : ℝ) : 𝕋))‖ ≤ ‖h‖ := fun θ => by
      rw [norm_mul]
      have a := (norm_add_le (h (θ : 𝕋)) (h ((-θ : ℝ) : 𝕋))).trans (add_le_add (h.norm_coe_le_norm _) (h.norm_coe_le_norm _))
      have : ‖(1 / 2 : ℂ)‖ = 1 / 2 := by norm_num
      rw [this]; linarith
    refine (norm_sub_le _ _).trans ?_
    have i1 : ‖∫ θ in (0 : ℝ)..π, (1 / 2 : ℂ) * (h (θ : 𝕋) + h ((-θ : ℝ) : 𝕋)) * (sin θ : ℂ)‖ ≤ ‖h‖ * |π - 0| := by
      refine intervalIntegral.norm_integral_le_of_norm_le_const fun θ _ => ?_
      rw [norm_mul]
      have : ‖((sin θ : ℝ) : ℂ)‖ ≤ 1 := by rw [Complex.norm_real]; exact abs_sin_le_one θ
      exact (mul_le_mul (half θ) this (norm_nonneg _) (norm_nonneg _)).trans_eq (mul_one _)
    rw [sub_zero, abs_of_pos pi_pos] at i1
    have i2 : ‖∑ i, (G.w i : ℂ) * ((1 / 2 : ℂ) * (h (arccos (G.at' i) : 𝕋) + h ((-arccos (G.at' i) : ℝ) : 𝕋)))‖ ≤ 2 * ‖h‖ := by
      refine (norm_sum_le _ _).trans ?_
      have e : 2 * ‖h‖ = ∑ i, G.w i * ‖h‖ := by rw [← Finset.sum_mul, G.total]
      rw [e]
      refine Finset.sum_le_sum fun i _ => ?_
      rw [norm_mul, Complex.norm_real, norm_of_nonneg (G.nonneg i)]
      exact mul_le_mul_of_nonneg_left (half _) (G.nonneg i)
    show _ ≤ (π + 2) * ‖h‖
    linarith

lemma offL_apply (h : C(𝕋, ℂ)) : offL G h = off G h := rfl

/-! ## On a cosine -/

lemma fourier_even (n : ℤ) (θ : ℝ) : (1 / 2 : ℂ) * (AddCircle.fourier n (θ : 𝕋) + AddCircle.fourier n ((-θ : ℝ) : 𝕋)) = (cos (n * θ) : ℂ) := by
  rw [AddCircle.fourier_coe_apply, AddCircle.fourier_coe_apply]
  have hπ : (π : ℂ) ≠ 0 := by exact_mod_cast pi_pos.ne'
  have e1 : 2 * (π : ℂ) * Complex.I * n * θ / ((2 * π : ℝ) : ℂ) = (n * θ : ℂ) * Complex.I := by push_cast; field_simp
  have e2 : 2 * (π : ℂ) * Complex.I * n * ((-θ : ℝ) : ℂ) / ((2 * π : ℝ) : ℂ) = -(n * θ : ℂ) * Complex.I := by push_cast; field_simp
  rw [e1, e2]; push_cast; rw [Complex.cos]; ring

/-- `∫ cos(nθ) sin θ dθ` over half a turn, for an even `n`. -/
lemma integral_cos_sin {n : ℤ} (hn : Even n) (h2 : 2 ≤ |n|) : ∫ θ in (0 : ℝ)..π, cos (n * θ) * sin θ = -2 / ((n : ℝ) ^ 2 - 1) := by
  have a : ((n : ℝ) + 1) ≠ 0 := by
    intro h; have : (n : ℤ) = -1 := by exact_mod_cast (by linarith : (n : ℝ) = -1)
    rw [this] at h2; norm_num at h2
  have b : ((n : ℝ) - 1) ≠ 0 := by
    intro h; have : (n : ℤ) = 1 := by exact_mod_cast (by linarith : (n : ℝ) = 1)
    rw [this] at h2; norm_num at h2
  have d : ∀ θ : ℝ, HasDerivAt (fun θ : ℝ => -cos ((n + 1) * θ) / (2 * (n + 1)) + cos ((n - 1) * θ) / (2 * (n - 1))) (cos (n * θ) * sin θ) θ := fun θ => by
    have c1 : HasDerivAt (fun θ : ℝ => cos (((n : ℝ) + 1) * θ)) (-sin ((n + 1) * θ) * (n + 1)) θ :=
      ((hasDerivAt_cos _).comp θ ((hasDerivAt_id θ).const_mul ((n : ℝ) + 1))).congr_deriv (by simp)
    have c2 : HasDerivAt (fun θ : ℝ => cos (((n : ℝ) - 1) * θ)) (-sin ((n - 1) * θ) * (n - 1)) θ :=
      ((hasDerivAt_cos _).comp θ ((hasDerivAt_id θ).const_mul ((n : ℝ) - 1))).congr_deriv (by simp)
    refine ((c1.neg.div_const _).add (c2.div_const _)).congr_deriv ?_
    have s1 : sin (((n : ℝ) + 1) * θ) = sin (n * θ) * cos θ + cos (n * θ) * sin θ := by rw [add_mul, one_mul, sin_add]
    have s2 : sin (((n : ℝ) - 1) * θ) = sin (n * θ) * cos θ - cos (n * θ) * sin θ := by rw [sub_mul, one_mul, sin_sub]
    rw [s1, s2]; field_simp; ring
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun θ _ => d θ) ((by fun_prop : Continuous fun θ : ℝ => cos (n * θ) * sin θ).intervalIntegrable _ _)]
  have p0 : cos ((n : ℝ) * π) = 1 := by obtain ⟨m, rfl⟩ := hn; have := cos_int_mul_two_pi m; push_cast; rw [show ((m : ℝ) + m) * π = m * (2 * π) by ring]; exact this
  have q0 : sin ((n : ℝ) * π) = 0 := sin_int_mul_pi n
  have p1 : cos (((n : ℝ) + 1) * π) = -1 := by rw [add_mul, one_mul, cos_add, p0]; simp
  have p2 : cos (((n : ℝ) - 1) * π) = -1 := by rw [sub_mul, one_mul, cos_sub, p0]; simp
  have c : (n : ℝ) ^ 2 - 1 ≠ 0 := by rw [show (n : ℝ) ^ 2 - 1 = (n + 1) * (n - 1) by ring]; exact mul_ne_zero a b
  rw [p1, p2]; simp only [mul_zero, cos_zero]
  have : (n : ℝ) ^ 2 - 1 = (n + 1) * (n - 1) := by ring
  rw [this]; field_simp; ring

/-- The functional on the `n`-th wave: 0 up to 23 and for odd ones, and at most 32/15 in size. -/
lemma off_wave (n : ℤ) : ‖offL G (AddCircle.fourier n)‖ ≤ if Even n ∧ 24 ≤ |n| then 32 / 15 else 0 := by
  -- the wave is a polynomial of `cos θ`
  set p := Chebyshev.T ℝ n with hp
  have eS : (∑ i, (G.w i : ℂ) * ((1 / 2 : ℂ) * (AddCircle.fourier n (arccos (G.at' i) : 𝕋) + AddCircle.fourier n ((-arccos (G.at' i) : ℝ) : 𝕋)))) = ((∑ i, G.w i * p.eval (G.at' i) : ℝ) : ℂ) := by
    push_cast
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [fourier_even]
    have c := abs_le.1 (G.inside i)
    have : p.eval (G.at' i) = cos (n * arccos (G.at' i)) := by rw [hp, ← Chebyshev.T_real_cos, cos_arccos c.1 c.2]
    rw [this]
  have eI : (∫ θ in (0 : ℝ)..π, (1 / 2 : ℂ) * (AddCircle.fourier n (θ : 𝕋) + AddCircle.fourier n ((-θ : ℝ) : 𝕋)) * (sin θ : ℂ)) = ((∫ θ in (0 : ℝ)..π, cos (n * θ) * sin θ : ℝ) : ℂ) := by
    rw [← intervalIntegral.integral_ofReal]
    refine intervalIntegral.integral_congr fun θ _ => ?_
    rw [fourier_even]; push_cast; rfl
  have eP : ∫ θ in (0 : ℝ)..π, cos (n * θ) * sin θ = ∫ x in (-1 : ℝ)..1, p.eval x := by
    have h := intervalIntegral.integral_comp_mul_deriv (a := 0) (b := π) (f := cos) (f' := fun θ => -sin θ) (g := fun x => p.eval x) (fun θ _ => hasDerivAt_cos θ) (by fun_prop) p.continuous
    rw [cos_zero, cos_pi, intervalIntegral.integral_symm (-1) 1] at h
    have : ∫ x in (-1 : ℝ)..1, p.eval x = -∫ θ in (0 : ℝ)..π, ((fun x => p.eval x) ∘ cos) θ * -sin θ := by rw [h, neg_neg]
    rw [this, ← intervalIntegral.integral_neg]
    refine intervalIntegral.integral_congr fun θ _ => ?_
    simp only [Function.comp]; rw [hp, Chebyshev.T_real_cos]; ring
  have form : offL G (AddCircle.fourier n) = ((∫ θ in (0 : ℝ)..π, cos (n * θ) * sin θ) - ∑ i, G.w i * p.eval (G.at' i) : ℝ) := by
    rw [offL_apply]; unfold off; rw [eS, eI]; push_cast; rfl
  rw [form, Complex.norm_real, norm_eq_abs]
  by_cases h23 : |n| ≤ 23
  · have deg : p.natDegree ≤ 23 := by rw [hp, Chebyshev.natDegree_T]; have := Int.abs_eq_natAbs n; omega
    rw [eP, G.exact p deg, sub_self, abs_zero]
    split_ifs <;> norm_num
  · by_cases ev : Even n
    · have h24 : 24 ≤ |n| := by omega
      rw [ite_eq_left ⟨ev, h24⟩, integral_cos_sin ev (by omega)]
      have n2 : (576 : ℝ) ≤ (n : ℝ) ^ 2 := by
        have : (24 : ℝ) ≤ |(n : ℝ)| := by exact_mod_cast h24
        rw [← sq_abs]; nlinarith
      have s : |∑ i, G.w i * p.eval (G.at' i)| ≤ 2 := by
        refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
        rw [← G.total]
        refine Finset.sum_le_sum fun i _ => ?_
        have c := abs_le.1 (G.inside i)
        have : p.eval (G.at' i) = cos (n * arccos (G.at' i)) := by rw [hp, ← Chebyshev.T_real_cos, cos_arccos c.1 c.2]
        rw [abs_mul, abs_of_nonneg (G.nonneg i), this]
        exact mul_le_of_le_one_right (G.nonneg i) (abs_cos_le_one _)
      have t : |-2 / ((n : ℝ) ^ 2 - 1)| ≤ 2 / 15 := by
        rw [abs_div, abs_neg, abs_two, abs_of_pos (by linarith)]
        exact div_le_div_of_nonneg_left (by norm_num) (by norm_num) (by linarith)
      refine (abs_sub _ _).trans ?_
      linarith
    · -- odd: both are 0
      rw [ite_eq_right fun h => ev h.1]
      have on : Odd n := Int.not_even_iff_odd.1 ev
      have od : ∀ x, p.eval (-x) = -p.eval x := fun x => by rw [hp, Chebyshev.T_eval_neg]; simp [Int.negOnePow_odd n on]
      have z : ∫ x in (-1 : ℝ)..1, p.eval x = 0 := by
        have h := intervalIntegral.integral_comp_neg (a := (-1 : ℝ)) (b := 1) fun x => p.eval x
        simp only [od, neg_neg, intervalIntegral.integral_neg] at h
        linarith
      rw [eP, z, G.odd p od, sub_zero, abs_zero]

/-! ## An entire function -/

section Entire

variable {f : ℂ → ℂ} (hf : Differentiable ℂ f) (v ℓ : ℝ)

include hf

/-- `f` on the piece, as a function of the angle: at `v + ℓ cos θ`. -/
noncomputable def wave : C(𝕋, ℂ) := ⟨fun x => f (v + ℓ * ((AddCircle.toCircle x : ℂ).re : ℂ)), by
  have := hf.continuous
  have c : Continuous fun x : 𝕋 => (AddCircle.toCircle x : ℂ) := continuous_subtype_val.comp AddCircle.continuous_toCircle
  fun_prop⟩

lemma wave_apply (θ : ℝ) : wave hf v ℓ (θ : 𝕋) = f (v + ℓ * (cos θ : ℂ)) := by
  show f (v + ℓ * ((AddCircle.toCircle (θ : 𝕋) : ℂ).re : ℂ)) = _
  have e : 2 * π / (2 * π) * θ = θ := by have := pi_pos.ne'; field_simp
  rw [AddCircle.toCircle_apply_mk, e, Circle.coe_exp, Complex.exp_ofReal_mul_I_re]

/-- On the circle of the radius `r` the function that belongs to the angle is `f` on an ellipse. -/
lemma ellipse (r θ : ℝ) (hr : 0 < r) : (v + ℓ * ((circleMap 0 r θ + (circleMap 0 r θ)⁻¹) / 2) : ℂ) = ((v + ℓ / 2 * (r + 1 / r) * cos θ : ℝ) : ℂ) + ((ℓ / 2 * (r - 1 / r) * sin θ : ℝ) : ℂ) * Complex.I := by
  have hr' : (r : ℂ) ≠ 0 := by exact_mod_cast hr.ne'
  have e1 : circleMap 0 r θ = r * (Complex.cos θ + Complex.sin θ * Complex.I) := by rw [circleMap_zero, Complex.exp_mul_I]
  have e2 : (circleMap 0 r θ)⁻¹ = 1 / r * (Complex.cos θ - Complex.sin θ * Complex.I) := by
    rw [circleMap_zero, mul_inv, ← Complex.exp_neg, show -((θ : ℂ) * Complex.I) = ((-θ : ℂ)) * Complex.I by ring, Complex.exp_mul_I, Complex.cos_neg, Complex.sin_neg]; ring
  rw [e2, e1]; push_cast; ring

/-- **The coefficients fall as `ϱ^{-|n|}`.** -/
lemma coef_le {K ϱ : ℝ} (hℓ : 0 ≤ ℓ) (hϱ : 1 < ϱ) (hK : ∀ x y : ℝ, |x - v| ≤ ℓ / 2 * (ϱ + 1 / ϱ) → |y| ≤ ℓ / 2 * (ϱ - 1 / ϱ) → ‖f (x + y * Complex.I)‖ ≤ K) (n : ℤ) :
    ‖AddCircle.fourierCoeff (wave hf v ℓ) n‖ ≤ K * (1 / ϱ) ^ n.natAbs := by
  have h0 : 0 < ϱ := by linarith
  set g : ℂ → ℂ := fun z => z ^ (-n - 1) * f (v + ℓ * ((z + z⁻¹) / 2)) with hg
  have dg : ∀ z : ℂ, z ≠ 0 → DifferentiableAt ℂ g z := fun z hz => by
    refine ((differentiableAt_zpow (𝕜 := ℂ)).2 (Or.inl hz)).mul ((hf _).comp z ?_)
    have := differentiableAt_inv (𝕜 := ℂ) hz
    fun_prop
  -- the coefficient is an integral over the unit circle
  have c1 : AddCircle.fourierCoeff (wave hf v ℓ) n = (2 * π * Complex.I : ℂ)⁻¹ • ∮ z in C(0, 1), g z := by
    rw [AddCircle.fourierCoeff_eq_intervalIntegral _ n 0, zero_add]
    unfold circleIntegral
    rw [← intervalIntegral.integral_smul, ← intervalIntegral.integral_smul]
    refine intervalIntegral.integral_congr fun θ _ => ?_
    simp only
    rw [wave_apply, deriv_circleMap, hg]
    have u : circleMap 0 1 θ ≠ 0 := circleMap_ne_center one_ne_zero
    have e := ellipse hf v ℓ 1 θ one_pos
    simp only
    rw [e]
    have hπ : (π : ℂ) ≠ 0 := by exact_mod_cast pi_pos.ne'
    have x1 : ((v + ℓ / 2 * (1 + 1 / 1) * cos θ : ℝ) : ℂ) + ((ℓ / 2 * (1 - 1 / 1) * sin θ : ℝ) : ℂ) * Complex.I = v + ℓ * (cos θ : ℂ) := by push_cast; ring
    rw [x1]
    have x2 : (AddCircle.fourier (-n) (θ : 𝕋) : ℂ) = circleMap 0 1 θ ^ (-n) := by
      rw [AddCircle.fourier_coe_apply, circleMap_zero, Complex.ofReal_one, one_mul, ← Complex.exp_int_mul]
      congr 1; push_cast; field_simp
    rw [x2, zpow_sub_one₀ u]
    simp only [smul_eq_mul, Complex.real_smul]
    push_cast
    have := Complex.I_ne_zero
    field_simp
  -- and over any other
  have any : ∀ r : ℝ, 0 < r → (∮ z in C(0, 1), g z) = ∮ z in C(0, r), g z := fun r hr => by
    have move : ∀ a b : ℝ, 0 < a → a ≤ b → (∮ z in C(0, b), g z) = ∮ z in C(0, a), g z := fun a b ha hab => by
      have nz : ∀ z ∉ Metric.ball (0 : ℂ) a, z ≠ 0 := fun z hz e => hz (by rw [e]; exact Metric.mem_ball_self ha)
      refine Complex.circleIntegral_eq_of_differentiable_on_annulus_off_countable ha hab countable_empty (fun z hz => (dg z (nz z hz.2)).continuousAt.continuousWithinAt) fun z hz => dg z ?_
      exact nz z fun h => hz.1.2 (Metric.ball_subset_closedBall h)
    rcases le_total r 1 with h | h
    · exact move r 1 hr h
    · exact (move 1 r one_pos h).symm
  -- on the circle of the radius `ϱ` or `1 / ϱ`
  have bound : ∀ r : ℝ, (r = ϱ ∨ r = 1 / ϱ) → ‖AddCircle.fourierCoeff (wave hf v ℓ) n‖ ≤ r * (r ^ (-n - 1) * K) := fun r hr => by
    have r0 : 0 < r := by rcases hr with e | e <;> rw [e] <;> positivity
    rw [c1, any r r0]
    refine circleIntegral.norm_two_pi_i_inv_smul_integral_le_of_norm_le_const r0.le fun z hz => ?_
    obtain ⟨θ, rfl⟩ : ∃ θ : ℝ, circleMap 0 r θ = z := by
      have : z ∈ Set.range (circleMap 0 r) := by rw [range_circleMap, abs_of_pos r0]; exact hz
      exact this
    have nn : ‖circleMap 0 r θ‖ = r := by simp [abs_of_pos r0]
    rw [hg]; simp only
    rw [norm_mul, norm_zpow, nn, ellipse hf v ℓ r θ r0]
    refine mul_le_mul_of_nonneg_left (hK _ _ ?_ ?_) (by positivity)
    · have e : r + 1 / r = ϱ + 1 / ϱ := by rcases hr with e | e <;> rw [e]; rw [one_div_one_div]; ring
      rw [e, add_sub_cancel_left, abs_mul, abs_of_nonneg (by positivity)]
      exact mul_le_of_le_one_right (by positivity) (abs_cos_le_one θ)
    · have p : 0 ≤ ϱ - 1 / ϱ := by
        have : 1 / ϱ ≤ 1 := by rw [div_le_one h0]; exact hϱ.le
        linarith
      have e : |r - 1 / r| = ϱ - 1 / ϱ := by
        rcases hr with e | e <;> rw [e]
        · exact abs_of_nonneg p
        · rw [one_div_one_div, abs_sub_comm]; exact abs_of_nonneg p
      rw [abs_mul, abs_mul, e, abs_of_nonneg (by positivity : 0 ≤ ℓ / 2)]
      exact mul_le_of_le_one_right (by positivity) (abs_sin_le_one θ)
  have pw : ∀ r : ℝ, 0 < r → r * (r ^ (-n - 1) * K) = K * r ^ (-n) := fun r hr => by rw [zpow_sub_one₀ hr.ne']; field_simp
  rcases le_total 0 n with h | h
  · have b := bound ϱ (Or.inl rfl)
    rw [pw ϱ h0] at b
    refine b.trans_eq ?_
    obtain ⟨m, rfl⟩ := Int.eq_ofNat_of_zero_le h
    simp [zpow_neg]
  · have b := bound (1 / ϱ) (Or.inr rfl)
    rw [pw _ (by positivity)] at b
    refine b.trans_eq ?_
    obtain ⟨m, hm⟩ := Int.eq_ofNat_of_zero_le (neg_nonneg.2 h)
    have : n.natAbs = m := by omega
    rw [this, hm]; norm_cast

/-- **What the sum over the twelve places is off by** (Trefethen 2013, Theorem 19.3). On the rectangle about the ellipse with the half axes `ℓ (ϱ ± 1/ϱ) / 2` about `v` the entire `f` is at most `K` in size. -/
theorem gauss_error {K ϱ : ℝ} (hℓ : 0 < ℓ) (hϱ : 1 < ϱ) (hK : ∀ x y : ℝ, |x - v| ≤ ℓ / 2 * (ϱ + 1 / ϱ) → |y| ≤ ℓ / 2 * (ϱ - 1 / ϱ) → ‖f (x + y * Complex.I)‖ ≤ K) :
    ‖(∫ x in (v - ℓ)..(v + ℓ), f x) - ℓ * ∑ i, (G.w i : ℂ) * f ((v + ℓ * G.at' i : ℝ) : ℂ)‖ ≤ ℓ * (64 / 15 * K * (ϱ⁻¹ ^ 24 / (1 - ϱ⁻¹ ^ 2))) := by
  have h0 : 0 < ϱ := by linarith
  have q0 : 0 < ϱ⁻¹ := inv_pos.2 h0
  have q1 : ϱ⁻¹ < 1 := inv_lt_one_of_one_lt₀ hϱ
  have K0 : 0 ≤ K := (norm_nonneg _).trans (hK v 0 (by rw [sub_self, abs_zero]; positivity) (by
    rw [abs_zero]
    have : 1 / ϱ ≤ 1 := by rw [div_le_one h0]; exact hϱ.le
    exact mul_nonneg (by positivity) (by linarith)))
  -- the functional is what is asked for
  have form : (∫ x in (v - ℓ)..(v + ℓ), f x) - ℓ * ∑ i, (G.w i : ℂ) * f ((v + ℓ * G.at' i : ℝ) : ℂ) = ℓ * offL G (wave hf v ℓ) := by
    rw [offL_apply]; unfold off
    have ev : ∀ θ : ℝ, (1 / 2 : ℂ) * (wave hf v ℓ (θ : 𝕋) + wave hf v ℓ ((-θ : ℝ) : 𝕋)) = f (v + ℓ * (cos θ : ℂ)) := fun θ => by rw [wave_apply, wave_apply, cos_neg]; ring
    have s : ∑ i, (G.w i : ℂ) * ((1 / 2 : ℂ) * (wave hf v ℓ (arccos (G.at' i) : 𝕋) + wave hf v ℓ ((-arccos (G.at' i) : ℝ) : 𝕋))) = ∑ i, (G.w i : ℂ) * f ((v + ℓ * G.at' i : ℝ) : ℂ) := by
      refine Finset.sum_congr rfl fun i _ => ?_
      have c := abs_le.1 (G.inside i)
      rw [ev, cos_arccos c.1 c.2]; push_cast; rfl
    rw [s]
    have cf : Continuous fun x : ℝ => f x := hf.continuous.comp Complex.continuous_ofReal
    have i1 : (∫ θ in (0 : ℝ)..π, (1 / 2 : ℂ) * (wave hf v ℓ (θ : 𝕋) + wave hf v ℓ ((-θ : ℝ) : 𝕋)) * (sin θ : ℂ)) = ∫ x in (-1 : ℝ)..1, f ((v + ℓ * x : ℝ) : ℂ) := by
      have h := intervalIntegral.integral_deriv_smul_comp (a := 0) (b := π) (f := cos) (f' := fun θ => -sin θ) (g := fun x : ℝ => f ((v + ℓ * x : ℝ) : ℂ)) (fun θ _ => hasDerivAt_cos θ) (by fun_prop) (cf.comp (by fun_prop))
      rw [cos_zero, cos_pi, intervalIntegral.integral_symm (-1) 1] at h
      have e : (∫ x in (-1 : ℝ)..1, f ((v + ℓ * x : ℝ) : ℂ)) = -∫ θ in (0 : ℝ)..π, -sin θ • ((fun x : ℝ => f ((v + ℓ * x : ℝ) : ℂ)) ∘ cos) θ := by rw [h, neg_neg]
      rw [e, ← intervalIntegral.integral_neg]
      refine intervalIntegral.integral_congr fun θ _ => ?_
      simp only [Function.comp]; rw [ev]; simp only [Complex.real_smul]; push_cast; ring
    rw [i1]
    have i2 : (∫ x in (v - ℓ)..(v + ℓ), f x) = ℓ * ∫ x in (-1 : ℝ)..1, f ((v + ℓ * x : ℝ) : ℂ) := by
      have h := intervalIntegral.smul_integral_comp_add_mul (a := (-1 : ℝ)) (b := 1) (fun x : ℝ => f x) ℓ v
      rw [Complex.real_smul] at h
      rw [h]; congr 1 <;> ring
    rw [i2]; ring
  rw [form, norm_mul, Complex.norm_real, norm_of_nonneg hℓ.le]
  refine mul_le_mul_of_nonneg_left ?_ hℓ.le
  -- the series
  have cb := coef_le hf v ℓ hℓ.le hϱ hK
  have geo : Summable fun n : ℤ => K * (1 / ϱ) ^ n.natAbs := by
    refine Summable.mul_left K (Summable.of_nat_of_neg ?_ ?_) <;> simp only [Int.natAbs_neg, Int.natAbs_natCast, one_div] <;> exact summable_geometric_of_lt_one q0.le q1
  have sm : Summable (AddCircle.fourierCoeff (wave hf v ℓ)) := Summable.of_norm_bounded geo cb
  have ser := (AddCircle.hasSum_fourier_series_of_summable sm).mapL (offL G)
  simp only [map_smul, smul_eq_mul] at ser
  rw [← ser.tsum_eq]
  -- the terms that are not 0
  set b : ℤ → ℝ := fun n => if Even n ∧ 24 ≤ |n| then K * (1 / ϱ) ^ n.natAbs * (32 / 15) else 0 with hb
  have tb : ∀ n, ‖AddCircle.fourierCoeff (wave hf v ℓ) n * offL G (AddCircle.fourier n)‖ ≤ b n := fun n => by
    rw [norm_mul]
    have w := off_wave G n
    rw [hb]; simp only
    split_ifs at w ⊢ with h
    · exact mul_le_mul (cb n) w (norm_nonneg _) (by positivity)
    · have : ‖offL G (AddCircle.fourier n)‖ = 0 := le_antisymm w (norm_nonneg _)
      rw [this, mul_zero]
  have half : HasSum (fun m : ℕ => K * ϱ⁻¹ ^ (24 + 2 * m) * (32 / 15)) (32 / 15 * K * (ϱ⁻¹ ^ 24 / (1 - ϱ⁻¹ ^ 2))) := by
    have g := (hasSum_geometric_of_lt_one (r := ϱ⁻¹ ^ 2) (by positivity) (pow_lt_one₀ q0.le q1 (by norm_num))).mul_left (32 / 15 * K * ϱ⁻¹ ^ 24)
    have e : 32 / 15 * K * (ϱ⁻¹ ^ 24 / (1 - ϱ⁻¹ ^ 2)) = 32 / 15 * K * ϱ⁻¹ ^ 24 * (1 - ϱ⁻¹ ^ 2)⁻¹ := by rw [div_eq_mul_inv]; ring
    rw [e]
    refine g.congr_fun fun m => ?_
    rw [pow_add, pow_mul]; ring
  have side : ∀ s : ℕ → ℤ, Function.Injective s → (∀ m, (s m).natAbs = 24 + 2 * m) → HasSum (fun m => b (s m)) (32 / 15 * K * (ϱ⁻¹ ^ 24 / (1 - ϱ⁻¹ ^ 2))) := fun s _ hs => by
    refine half.congr_fun fun m => ?_
    have c : Even (s m) ∧ 24 ≤ |s m| := by
      have := hs m
      have ab := Int.abs_eq_natAbs (s m)
      constructor
      · rw [← Int.natAbs_even, this]; exact ⟨12 + m, by ring⟩
      · omega
    rw [hb]; simp only; rw [ite_eq_left c, hs m, one_div]
  have total : HasSum b (32 / 15 * K * (ϱ⁻¹ ^ 24 / (1 - ϱ⁻¹ ^ 2)) + 32 / 15 * K * (ϱ⁻¹ ^ 24 / (1 - ϱ⁻¹ ^ 2))) := by
    set s : ℕ ⊕ ℕ → ℤ := Sum.elim (fun m => 24 + 2 * m) (fun m => -(24 + 2 * m)) with hs
    have inj : Function.Injective s := by
      rintro (a | a) (c | c) h <;> simp only [hs, Sum.elim_inl, Sum.elim_inr] at h
      · congr 1; omega
      · omega
      · omega
      · congr 1; omega
    have z : ∀ n ∉ Set.range s, b n = 0 := fun n hn => by
      rw [hb]; simp only
      refine ite_eq_right fun ⟨⟨k, hk⟩, h24⟩ => hn ?_
      rcases le_total 0 n with h | h
      · rw [abs_of_nonneg h] at h24
        exact ⟨Sum.inl (n / 2 - 12).toNat, by simp only [hs, Sum.elim_inl]; omega⟩
      · rw [abs_of_nonpos h] at h24
        exact ⟨Sum.inr (-n / 2 - 12).toNat, by simp only [hs, Sum.elim_inr]; omega⟩
    refine (inj.hasSum_iff z).1 (HasSum.sum ?_ ?_)
    · exact side (fun m : ℕ => 24 + 2 * m) (fun a c h => by simp only at h; omega) fun m => by omega
    · exact side (fun m : ℕ => -(24 + 2 * m)) (fun a c h => by simp only at h; omega) fun m => by omega
  refine (tsum_of_norm_bounded total tb).trans (le_of_eq ?_)
  ring

end Entire

end Surpyval.GammaDirectGauss

#print axioms Surpyval.GammaDirectGauss.gauss_error
