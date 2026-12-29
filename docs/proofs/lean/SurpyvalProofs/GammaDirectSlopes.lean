import SurpyvalProofs.GammaDirectScale

/-!
# The slopes of a failure's part, and of a running unit's

Lemma 1 of `docs/proofs/gamma_direct.rst`. The unknowns are `κ = log k` and `θ = log m`; `τ` is the log of an age, and along a line they are `κ + h a` and `θ + h b`. `gOf` is `g = -log N - P`.

* `slope_one`, `slope_two`, `slope_three`: the first three slopes of `g` along any line, with the coefficients of the page (`gOne`, `gTwo`, `gThree`).
* `rise_le`: `k |e| ≤ 2 P + √(2 k P)`, step (1) of Lemma 2.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaDirectSlopes

open GammaDirectLaw GammaDirectDigamma GammaDirectScale

/-- `P = k (e^w - 1 - w)`, `w = τ - θ`. -/
noncomputable def pOf (κ θ τ : ℝ) : ℝ := exp κ * phi (τ - θ)

/-- `k e = k (e^w - 1)`. -/
noncomputable def eOf (κ θ τ : ℝ) : ℝ := exp κ * (exp (τ - θ) - 1)

/-- `g = -log N - P`. -/
noncomputable def gOf (κ θ τ : ℝ) : ℝ := -log (bigN (exp κ)) - pOf κ θ τ

/-- The first slope of `g` along the direction `(a, b)`: `g_κ = β - P`, `g_θ = k e`. -/
noncomputable def gOne (a b κ θ τ : ℝ) : ℝ := a * (beta (exp κ) - pOf κ θ τ) + b * eOf κ θ τ

/-- The second: `g_κκ = β - A - P`, `g_κθ = k e`, `g_θθ = -k (1 + e)`. -/
noncomputable def gTwo (a b κ θ τ : ℝ) : ℝ :=
  a ^ 2 * (beta (exp κ) - spread (exp κ) - pOf κ θ τ) + 2 * a * b * eOf κ θ τ - b ^ 2 * (exp κ + eOf κ θ τ)

/-- The third: `g_κκκ = β - A - k A' - P`, `g_κκθ = k e`, `g_κθθ = -k (1 + e)`, `g_θθθ = k (1 + e)`. -/
noncomputable def gThree (a b κ θ τ : ℝ) : ℝ :=
  a ^ 3 * (beta (exp κ) - spread (exp κ) - exp κ * spreadSlope (exp κ) - pOf κ θ τ) + 3 * a ^ 2 * b * eOf κ θ τ - 3 * a * b ^ 2 * (exp κ + eOf κ θ τ) + b ^ 3 * (exp κ + eOf κ θ τ)

/-! ## Along a line -/

section Line

variable (κ θ a b τ h : ℝ)

lemma line_kappa : HasDerivAt (fun h : ℝ => κ + h * a) a h := by simpa using ((hasDerivAt_id h).mul_const a).const_add κ

lemma line_k : HasDerivAt (fun h : ℝ => exp (κ + h * a)) (exp (κ + h * a) * a) h := (line_kappa κ a h).exp

lemma line_w : HasDerivAt (fun h : ℝ => τ - (θ + h * b)) (-b) h := (line_kappa θ b h).const_sub τ

lemma line_p : HasDerivAt (fun h => pOf (κ + h * a) (θ + h * b) τ) (a * pOf (κ + h * a) (θ + h * b) τ - b * eOf (κ + h * a) (θ + h * b) τ) h := by
  refine ((line_k κ a h).mul ((hasDerivAt_phi _).comp h (line_w θ b τ h))).congr_deriv ?_
  simp only [pOf, eOf, Function.comp]; ring

lemma line_e : HasDerivAt (fun h => eOf (κ + h * a) (θ + h * b) τ) (a * eOf (κ + h * a) (θ + h * b) τ - b * (exp (κ + h * a) + eOf (κ + h * a) (θ + h * b) τ)) h := by
  refine ((line_k κ a h).mul ((line_w θ b τ h).exp.sub_const 1)).congr_deriv ?_
  unfold eOf; ring

/-- The slope of `β` in `log k` is `β - A`. -/
lemma hasDerivAt_beta (κ : ℝ) : HasDerivAt (fun κ => beta (exp κ)) (beta (exp κ) - spread (exp κ)) κ := by
  have hk := exp_pos κ
  have d := ((hasDerivAt_id (exp κ)).mul (hasDerivAt_gap hk)).comp κ (hasDerivAt_exp κ)
  refine d.congr_deriv ?_
  unfold beta gap; simp; field_simp; ring

lemma line_beta : HasDerivAt (fun h => beta (exp (κ + h * a))) (a * (beta (exp (κ + h * a)) - spread (exp (κ + h * a)))) h :=
  ((hasDerivAt_beta _).comp h (line_kappa κ a h)).congr_deriv (by ring)

lemma line_spread : HasDerivAt (fun h => spread (exp (κ + h * a))) (a * (exp (κ + h * a) * spreadSlope (exp (κ + h * a)))) h := by
  have d : HasDerivAt spread (spreadSlope (exp (κ + h * a))) ((fun h => exp (κ + h * a)) h) := hasDerivAt_spread (exp_pos _)
  refine (d.comp h (line_k κ a h)).congr_deriv ?_
  ring

/-- **Lemma 1** of gamma_direct.rst, the first slopes of `g`. -/
theorem slope_one : HasDerivAt (fun h => gOf (κ + h * a) (θ + h * b) τ) (gOne a b (κ + h * a) (θ + h * b) τ) h := by
  refine (((hasDerivAt_logN _).comp h (line_kappa κ a h)).neg.sub (line_p κ θ a b τ h)).congr_deriv ?_
  unfold gOne; ring

/-- **Lemma 1** of gamma_direct.rst, the second slopes of `g`. -/
theorem slope_two : HasDerivAt (fun h => gOne a b (κ + h * a) (θ + h * b) τ) (gTwo a b (κ + h * a) (θ + h * b) τ) h := by
  refine ((((line_beta κ a h).sub (line_p κ θ a b τ h)).const_mul a).add ((line_e κ θ a b τ h).const_mul b)).congr_deriv ?_
  unfold gTwo; ring

/-- **Lemma 1** of gamma_direct.rst, the third slopes of `g`. -/
theorem slope_three : HasDerivAt (fun h => gTwo a b (κ + h * a) (θ + h * b) τ) (gThree a b (κ + h * a) (θ + h * b) τ) h := by
  refine (((((line_beta κ a h).sub (line_spread κ a h)).sub (line_p κ θ a b τ h)).const_mul (a ^ 2)).add ((line_e κ θ a b τ h).const_mul (2 * a * b))).sub
    (((line_k κ a h).add (line_e κ θ a b τ h)).const_mul (b ^ 2)) |>.congr_deriv ?_
  unfold gThree; ring

end Line

/-! ## Sizes -/

lemma pOf_nonneg (κ θ τ : ℝ) : 0 ≤ pOf κ θ τ := mul_nonneg (exp_pos _).le (phi_nonneg _)

/-- `(e^w - 1)² ≤ 2 φ(w) (1 + (e^w - 1)₊)`. -/
lemma sq_le_phi (w : ℝ) : (exp w - 1) ^ 2 ≤ 2 * phi w * |exp w - 1| + 2 * phi w := by
  have cp := continuous_phi
  have c1 : Continuous fun w => 2 * exp w * phi w - (exp w - 1) ^ 2 := by fun_prop
  have c2 : Continuous fun w => 2 * phi w - (exp w - 1) ^ 2 := by fun_prop
  rcases le_total 0 w with h | h
  · rw [abs_of_nonneg (by linarith [add_one_le_exp w])]
    have m : MonotoneOn (fun w => 2 * exp w * phi w - (exp w - 1) ^ 2) (Ici 0) := by
      refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici 0) (f' := fun w => 2 * exp w * phi w) c1.continuousOn (fun x _ => ?_) fun x _ => ?_
      · have d := (((hasDerivAt_exp x).const_mul 2).mul (hasDerivAt_phi x)).sub (((hasDerivAt_exp x).sub_const 1).pow 2)
        refine (d.congr_deriv ?_).hasDerivWithinAt
        simp; ring
      · have := phi_nonneg x; positivity
    have := m (mem_Ici.2 le_rfl) (mem_Ici.2 h) h
    simp [phi_zero] at this; linarith
  · have m : AntitoneOn (fun w => 2 * phi w - (exp w - 1) ^ 2) (Iic 0) := by
      refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Iic 0) (f' := fun w => -2 * (exp w - 1) ^ 2) c2.continuousOn (fun x _ => ?_) fun x _ => ?_
      · have d := ((hasDerivAt_phi x).const_mul 2).sub (((hasDerivAt_exp x).sub_const 1).pow 2)
        refine (d.congr_deriv ?_).hasDerivWithinAt
        simp; ring
      · have := sq_nonneg (exp x - 1); linarith
    have := m (mem_Iic.2 h) (mem_Iic.2 le_rfl) h
    simp [phi_zero] at this
    have := mul_nonneg (mul_nonneg zero_le_two (phi_nonneg w)) (abs_nonneg (exp w - 1))
    linarith

lemma eOf_sq (κ θ τ : ℝ) : eOf κ θ τ ^ 2 ≤ 2 * pOf κ θ τ * |eOf κ θ τ| + 2 * exp κ * pOf κ θ τ := by
  have hk := exp_pos κ
  have := mul_le_mul_of_nonneg_left (sq_le_phi (τ - θ)) (sq_nonneg (exp κ))
  have e : |eOf κ θ τ| = exp κ * |exp (τ - θ) - 1| := by unfold eOf; rw [abs_mul, abs_of_pos hk]
  rw [e]; unfold eOf pOf; linarith

/-- **Lemma 2** of gamma_direct.rst, step (1): `k |e| ≤ 2 P + √(2 k P)`. -/
theorem rise_le (κ θ τ : ℝ) : |eOf κ θ τ| ≤ 2 * pOf κ θ τ + √(2 * exp κ * pOf κ θ τ) := by
  have hp := pOf_nonneg κ θ τ
  have hq := eOf_sq κ θ τ
  set s := √(2 * exp κ * pOf κ θ τ) with hs
  have s0 : 0 ≤ s := sqrt_nonneg _
  have s2 : s ^ 2 = 2 * exp κ * pOf κ θ τ := sq_sqrt (by have := exp_pos κ; positivity)
  by_contra hc
  push Not at hc
  have e2 : eOf κ θ τ ^ 2 = |eOf κ θ τ| ^ 2 := (sq_abs _).symm
  rw [e2, ← s2] at hq
  have : 0 < |eOf κ θ τ| := by linarith
  nlinarith

/-- So `k |e| ≤ (3 + k) (1 + P)`. -/
lemma eOf_le (κ θ τ : ℝ) : |eOf κ θ τ| ≤ (3 + exp κ) * (1 + pOf κ θ τ) := by
  have hp := pOf_nonneg κ θ τ
  have hk := exp_pos κ
  have h := rise_le κ θ τ
  have : √(2 * exp κ * pOf κ θ τ) ≤ exp κ + pOf κ θ τ := by
    refine sqrt_le_iff.2 ⟨by positivity, ?_⟩
    nlinarith [sq_nonneg (exp κ), sq_nonneg (pOf κ θ τ)]
  nlinarith

end Surpyval.GammaDirectSlopes

#print axioms Surpyval.GammaDirectSlopes.slope_one
#print axioms Surpyval.GammaDirectSlopes.slope_two
#print axioms Surpyval.GammaDirectSlopes.slope_three
#print axioms Surpyval.GammaDirectSlopes.rise_le
