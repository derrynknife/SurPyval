import SurpyvalProofs.CopulasSix

/-!
# The normal density of some of the series

`docs/proofs/copulas.rst`, the Gaussian of several series: integrated over the scores of some series,
the normal density is that of the others, with their block of the matrix (`marginal`).
-/

open Set Matrix MeasureTheory

namespace Surpyval.CopulasMarginal

open CopulasMatrices CopulasCensored

/-! ## The integral of `exp (-yᵀ T y / 2)` -/

section

variable {c : Type*} [Fintype c] [DecidableEq c]

lemma sq_integral : ∫ y : c → ℝ, Real.exp (-((y ⬝ᵥ y) / 2)) = √(2 * Real.pi) ^ Fintype.card c := by
  have e : ∀ y : c → ℝ, Real.exp (-((y ⬝ᵥ y) / 2)) = ∏ i, Real.exp (-(1 / 2) * y i ^ 2) := fun y => by
    rw [← Real.exp_sum, ← Finset.mul_sum]
    congr 1
    simp only [dotProduct, sq]; ring
  simp only [e]
  rw [integral_fintype_prod_volume_eq_prod (fun (_ : c) (x : ℝ) => Real.exp (-(1 / 2) * x ^ 2))]
  simp only [integral_gaussian, Finset.prod_const, Finset.card_univ]
  congr 2; ring

lemma gauss_integral {T : Matrix c c ℝ} (hT : T.PosDef) :
    ∫ y : c → ℝ, Real.exp (-((y ⬝ᵥ (T *ᵥ y)) / 2)) = √(2 * Real.pi) ^ Fintype.card c / √T.det := by
  obtain ⟨B, d, hB, e, -⟩ := together hT (isHermitian_one (n := c) (α := ℝ))
  have b0 : Bᵀ.det ≠ 0 := by rw [det_transpose]; exact hB.ne_zero
  have f : ∀ y : c → ℝ, y ⬝ᵥ (T *ᵥ y) = (Bᵀ *ᵥ y) ⬝ᵥ (Bᵀ *ᵥ y) := fun y => by
    rw [e, ← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose]
  have g : Continuous fun y : c → ℝ => Real.exp (-((y ⬝ᵥ y) / 2)) := by
    simp only [dotProduct]; fun_prop
  have m : Measurable fun y : c → ℝ => Bᵀ.mulVecLin y := (LinearMap.continuous_of_finiteDimensional _).measurable
  have h := integral_map (μ := volume) m.aemeasurable (f := fun y : c → ℝ => Real.exp (-((y ⬝ᵥ y) / 2)))
    g.aestronglyMeasurable
  rw [Real.map_matrix_volume_pi_eq_smul_volume_pi b0, integral_smul_measure, sq_integral,
    ENNReal.toReal_ofReal (abs_nonneg _)] at h
  simp only [f]
  simp only [mulVecLin_apply, smul_eq_mul] at h
  rw [← h, e, det_mul, det_transpose, Real.sqrt_mul_self_eq_abs, abs_inv]
  ring

end

/-! ## Blocks -/

section

variable {s c : Type*} [Fintype s] [Fintype c] [DecidableEq s] [DecidableEq c]
variable {X : Matrix (s ⊕ c) (s ⊕ c) ℝ} (hX : X.PosDef)
include hX

/-- With `X⁻¹ = (P, Q; Qᵀ, T)` and `A` the first block of `X`: `T` is positive definite,
`(P - Q T⁻¹ Qᵀ) A = 1`, and `det X * det T = det A`. -/
lemma blocks : X.toBlocks₁₁.PosDef ∧ X⁻¹.toBlocks₂₂.PosDef ∧
    X⁻¹.toBlocks₂₁ = X⁻¹.toBlocks₁₂ᵀ ∧
    X.toBlocks₁₁⁻¹ = X⁻¹.toBlocks₁₁ - X⁻¹.toBlocks₁₂ * X⁻¹.toBlocks₂₂⁻¹ * X⁻¹.toBlocks₂₁ ∧
    X.det * X⁻¹.toBlocks₂₂.det = X.toBlocks₁₁.det := by
  have pA : X.toBlocks₁₁.PosDef := hX.submatrix Sum.inl_injective
  have pT : X⁻¹.toBlocks₂₂.PosDef := hX.inv.submatrix Sum.inr_injective
  have sy : X⁻¹ᵀ = X⁻¹ := by simpa [IsHermitian] using hX.inv.1
  have q : X⁻¹.toBlocks₂₁ = X⁻¹.toBlocks₁₂ᵀ := by
    ext i j; exact (congrFun (congrFun sy (Sum.inr i)) (Sum.inl j)).symm
  have uT : IsUnit X⁻¹.toBlocks₂₂.det := pT.isUnit.map detMonoidHom
  have one : X⁻¹ * X = 1 := nonsing_inv_mul _ (hX.isUnit.map detMonoidHom)
  rw [← fromBlocks_toBlocks X⁻¹, ← fromBlocks_toBlocks X, fromBlocks_multiply, ← fromBlocks_one,
    fromBlocks_inj] at one
  simp only [toBlocks_fromBlocks₁₁, toBlocks_fromBlocks₁₂, toBlocks_fromBlocks₂₁, toBlocks_fromBlocks₂₂,
    fromBlocks_toBlocks] at one
  obtain ⟨o1, -, o3, -⟩ := one
  set P := X⁻¹.toBlocks₁₁
  set Q := X⁻¹.toBlocks₁₂
  set Q' := X⁻¹.toBlocks₂₁
  set T := X⁻¹.toBlocks₂₂
  have o4 : X.toBlocks₂₁ = -(T⁻¹ * Q' * X.toBlocks₁₁) := by
    have : T⁻¹ * (Q' * X.toBlocks₁₁ + T * X.toBlocks₂₁) = 0 := by rw [o3, Matrix.mul_zero]
    rw [Matrix.mul_add, ← Matrix.mul_assoc, ← Matrix.mul_assoc, nonsing_inv_mul _ uT, Matrix.one_mul] at this
    exact eq_neg_of_add_eq_zero_right this
  have sch : (P - Q * T⁻¹ * Q') * X.toBlocks₁₁ = 1 := by
    rw [o4] at o1
    rw [Matrix.sub_mul, ← o1, Matrix.mul_neg, sub_eq_add_neg]
    simp only [Matrix.mul_assoc]
  refine ⟨pA, pT, q, inv_eq_left_inv sch, ?_⟩
  have d1 : X⁻¹.det = T.det * (P - Q * T⁻¹ * Q').det := by
    haveI := invertibleOfIsUnitDet T uT
    conv_lhs => rw [← fromBlocks_toBlocks X⁻¹]
    rw [det_fromBlocks₂₂, invOf_eq_nonsing_inv]
  have d2 : (P - Q * T⁻¹ * Q').det * X.toBlocks₁₁.det = 1 := by rw [← det_mul, sch, det_one]
  have d3 : X⁻¹.det * X.det = 1 := by
    rw [← det_mul, nonsing_inv_mul _ (hX.isUnit.map detMonoidHom), det_one]
  calc X.det * T.det = X.det * T.det * ((P - Q * T⁻¹ * Q').det * X.toBlocks₁₁.det) := by rw [d2, mul_one]
    _ = (X⁻¹.det * X.det) * X.toBlocks₁₁.det := by rw [d1]; ring
    _ = _ := by rw [d3, one_mul]

/-- The square in the scores `y`, completed. -/
lemma square (x : s → ℝ) (y : c → ℝ) : form X (Sum.elim x y) = form X.toBlocks₁₁ x
    + (y + X⁻¹.toBlocks₂₂⁻¹ *ᵥ (X⁻¹.toBlocks₂₁ *ᵥ x)) ⬝ᵥ
      (X⁻¹.toBlocks₂₂ *ᵥ (y + X⁻¹.toBlocks₂₂⁻¹ *ᵥ (X⁻¹.toBlocks₂₁ *ᵥ x))) := by
  obtain ⟨-, pT, q, inv, -⟩ := blocks hX
  have uT : IsUnit X⁻¹.toBlocks₂₂.det := pT.isUnit.map detMonoidHom
  rw [form, form, inv]
  conv_lhs => rw [← fromBlocks_toBlocks X⁻¹]
  rw [fromBlocks_mulVec, sumElim_dotProduct_sumElim]
  simp only [Sum.elim_comp_inl, Sum.elim_comp_inr]
  set P := X⁻¹.toBlocks₁₁
  set Q := X⁻¹.toBlocks₁₂
  set Q' := X⁻¹.toBlocks₂₁
  set T := X⁻¹.toBlocks₂₂
  set w := T⁻¹ *ᵥ (Q' *ᵥ x) with hw
  have Tw : T *ᵥ w = Q' *ᵥ x := by rw [hw, mulVec_mulVec, mul_nonsing_inv _ uT, one_mulVec]
  have wT : w ⬝ᵥ (T *ᵥ y) = y ⬝ᵥ (Q' *ᵥ x) := by rw [swap_dot pT.1, Tw]
  have xQ : ∀ v, x ⬝ᵥ (Q *ᵥ v) = v ⬝ᵥ (Q' *ᵥ x) := fun v => by
    rw [q, dotProduct_mulVec, ← mulVec_transpose, dotProduct_comm]
  have xw : x ⬝ᵥ ((Q * T⁻¹ * Q') *ᵥ x) = w ⬝ᵥ (Q' *ᵥ x) := by
    rw [← mulVec_mulVec, ← mulVec_mulVec, xQ]
  simp only [mulVec_add, dotProduct_add, add_dotProduct, sub_mulVec, dotProduct_sub, Tw, wT, xQ, xw]
  ring

/-- **The density of some of the series**: integrated over the scores `y` of the others, the normal
density is that of `x` with its block of the matrix. -/
theorem marginal (x : s → ℝ) : ∫ y : c → ℝ, Real.exp (-(form X (Sum.elim x y) / 2))
    = √(2 * Real.pi) ^ Fintype.card c * (√X.det / √X.toBlocks₁₁.det) * Real.exp (-(form X.toBlocks₁₁ x / 2)) := by
  obtain ⟨pA, pT, -, -, dt⟩ := blocks hX
  set w := X⁻¹.toBlocks₂₂⁻¹ *ᵥ (X⁻¹.toBlocks₂₁ *ᵥ x) with hw
  have e : ∀ y : c → ℝ, Real.exp (-(form X (Sum.elim x y) / 2)) = Real.exp (-(form X.toBlocks₁₁ x / 2))
      * Real.exp (-(((y + w) ⬝ᵥ (X⁻¹.toBlocks₂₂ *ᵥ (y + w))) / 2)) := fun y => by
    rw [square hX, ← Real.exp_add]; congr 1; ring
  simp only [e]
  rw [integral_const_mul,
    integral_add_right_eq_self (fun y : c → ℝ => Real.exp (-((y ⬝ᵥ (X⁻¹.toBlocks₂₂ *ᵥ y)) / 2))) w,
    gauss_integral pT]
  have dX := hX.det_pos
  have dT := pT.det_pos
  rw [← dt, Real.sqrt_mul dX.le]
  have := (Real.sqrt_pos.mpr dX).ne'
  have := (Real.sqrt_pos.mpr dT).ne'
  field_simp

end

end Surpyval.CopulasMarginal

#print axioms Surpyval.CopulasMarginal.marginal
