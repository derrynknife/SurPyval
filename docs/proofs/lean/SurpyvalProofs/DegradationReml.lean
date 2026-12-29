import SurpyvalProofs.DegradationDeterminants
import SurpyvalProofs.DegradationInequalities

/-!
# The population of the paths (REML): the likelihood of one unit

For Theorem 17 of `degradation_joint.rst`: `y i = X i θ i + e i`, `θ i ~ Normal(Γ z i, Σ)`, noise of variance `s`. The covariance of the readings
of a unit is `X Σ X' + s I`; its determinant and its inverse go by `W = Σ + s (X' X)⁻¹`, the covariance of the unit's own best path.
-/

open Matrix

namespace Surpyval.DegradationReml

open Surpyval.DegradationDeterminants

variable {ν π κ : Type*} [Fintype ν] [DecidableEq ν] [Fintype π] [DecidableEq π] [Fintype κ] [DecidableEq κ]

/-- The covariance of a unit's readings. -/
def covOf (X : Matrix ν π ℝ) (S : Matrix π π ℝ) (s : ℝ) : Matrix ν ν ℝ := X * S * Xᵀ + s • 1

/-- That of its own best path, `Σ + s (X' X)⁻¹`. -/
noncomputable def pathCov (X : Matrix ν π ℝ) (S : Matrix π π ℝ) (s : ℝ) : Matrix π π ℝ := S + s • (Xᵀ * X)⁻¹

/-- The readings about the unit's own best path. -/
noncomputable def ownLeft (X : Matrix ν π ℝ) (y : ν → ℝ) : ν → ℝ := y - X *ᵥ ((Xᵀ * X)⁻¹ *ᵥ (Xᵀ *ᵥ y))

variable {X : Matrix ν π ℝ} {S : Matrix π π ℝ} {s : ℝ} {y : ν → ℝ}

omit [DecidableEq ν] [DecidableEq π] in
lemma gram_posDef (hX : Function.Injective X.mulVec) : (Xᵀ * X).PosDef := by
  have := PosDef.conjTranspose_mul_self X hX
  simpa using this

omit [Fintype ν] [DecidableEq π] in
lemma cov_posDef (X : Matrix ν π ℝ) (hS : S.PosSemidef) (hs : 0 < s) : (covOf X S s).PosDef := by
  have h1 : (X * S * Xᵀ).PosSemidef := by simpa using hS.mul_mul_conjTranspose_same X
  exact PosDef.posSemidef_add h1 (PosDef.one.smul hs)

omit [DecidableEq ν] in
lemma pathCov_posDef (hX : Function.Injective X.mulVec) (hS : S.PosSemidef) (hs : 0 < s) : (pathCov X S s).PosDef :=
  PosDef.posSemidef_add hS ((gram_posDef hX).inv.smul hs)

/-- `V X = X W X' X`. -/
lemma cov_mul (hX : Function.Injective X.mulVec) : covOf X S s * X = X * pathCov X S s * (Xᵀ * X) := by
  have hu : IsUnit (Xᵀ * X).det := (gram_posDef hX).det_pos.ne'.isUnit
  unfold covOf pathCov
  rw [Matrix.add_mul, Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.smul_mul, Matrix.one_mul,
    Matrix.mul_assoc X _⁻¹, nonsing_inv_mul _ hu, Matrix.mul_one]
  simp only [Matrix.mul_assoc]

/-- `X' V⁻¹ X = W⁻¹`. -/
lemma info_unit (hX : Function.Injective X.mulVec) (hS : S.PosSemidef) (hs : 0 < s) :
    Xᵀ * (covOf X S s)⁻¹ * X = (pathCov X S s)⁻¹ := by
  have hG : IsUnit (Xᵀ * X).det := (gram_posDef hX).det_pos.ne'.isUnit
  have hV : IsUnit (covOf X S s).det := (cov_posDef X hS hs).det_pos.ne'.isUnit
  have h1 : X = (covOf X S s)⁻¹ * X * pathCov X S s * (Xᵀ * X) := by
    have := congrArg (fun M => (covOf X S s)⁻¹ * M) (cov_mul (S := S) (s := s) hX)
    simp only [← Matrix.mul_assoc] at this
    rw [nonsing_inv_mul _ hV, Matrix.one_mul] at this
    simpa only [Matrix.mul_assoc] using this
  have h2 : (Xᵀ * (covOf X S s)⁻¹ * X) * pathCov X S s = 1 := by
    have h3 : Xᵀ * X = (Xᵀ * (covOf X S s)⁻¹ * X) * pathCov X S s * (Xᵀ * X) := by
      have := congrArg (fun M => Xᵀ * M) h1
      simpa only [Matrix.mul_assoc] using this
    calc (Xᵀ * (covOf X S s)⁻¹ * X) * pathCov X S s
        = (Xᵀ * (covOf X S s)⁻¹ * X) * pathCov X S s * ((Xᵀ * X) * (Xᵀ * X)⁻¹) := by rw [mul_nonsing_inv _ hG, Matrix.mul_one]
      _ = ((Xᵀ * (covOf X S s)⁻¹ * X) * pathCov X S s * (Xᵀ * X)) * (Xᵀ * X)⁻¹ := by simp only [Matrix.mul_assoc]
      _ = 1 := by rw [← h3, mul_nonsing_inv _ hG]
  exact (inv_eq_left_inv h2).symm

/-- `|V| s^p = s^n |W| |X' X|`. -/
lemma det_unit (hX : Function.Injective X.mulVec) (hs : 0 < s) :
    (covOf X S s).det * s ^ Fintype.card π = s ^ Fintype.card ν * ((pathCov X S s).det * (Xᵀ * X).det) := by
  have hu : IsUnit (Xᵀ * X).det := (gram_posDef hX).det_pos.ne'.isUnit
  have h1 : covOf X S s = s • (1 + (s⁻¹ • (X * S)) * Xᵀ) := by
    unfold covOf
    rw [smul_add, Matrix.smul_mul, smul_smul, mul_inv_cancel₀ hs.ne', one_smul]; abel
  have h3 : pathCov X S s * (Xᵀ * X) = s • (1 + (s⁻¹ • S) * (Xᵀ * X)) := by
    unfold pathCov
    rw [Matrix.add_mul, Matrix.smul_mul, nonsing_inv_mul _ hu, smul_add, Matrix.smul_mul, smul_smul, mul_inv_cancel₀ hs.ne',
      one_smul]
    abel
  rw [← det_mul, h3, h1, det_smul, det_smul, det_one_add_mul_comm]
  have h4 : (1 + Xᵀ * (s⁻¹ • (X * S))).det = (1 + (s⁻¹ • S) * (Xᵀ * X)).det := by
    rw [Matrix.mul_smul, ← Matrix.mul_assoc, ← Matrix.mul_smul, det_one_add_mul_comm]
  rw [h4]; ring

omit [DecidableEq ν] in
/-- The residuals about the own best path are across every column of `X`, -/
lemma ownLeft_across (hX : Function.Injective X.mulVec) (y : ν → ℝ) : Xᵀ *ᵥ ownLeft X y = 0 := by
  have hu : IsUnit (Xᵀ * X).det := (gram_posDef hX).det_pos.ne'.isUnit
  unfold ownLeft
  rw [mulVec_sub, mulVec_mulVec, mulVec_mulVec, mul_nonsing_inv _ hu, one_mulVec, sub_self]

/-- so `V⁻¹` divides them by `s`, and no path has a smaller sum `(y - X t)' V⁻¹ (y - X t)` than their squares over `s`. -/
lemma quad_unit (hX : Function.Injective X.mulVec) (hS : S.PosSemidef) (hs : 0 < s) (y : ν → ℝ) (t : π → ℝ) :
    ownLeft X y ⬝ᵥ ownLeft X y / s ≤ (y - X *ᵥ t) ⬝ᵥ ((covOf X S s)⁻¹ *ᵥ (y - X *ᵥ t)) := by
  set r := ownLeft X y with hr
  set u := (Xᵀ * X)⁻¹ *ᵥ (Xᵀ *ᵥ y) - t with hu
  have hV := cov_posDef X hS hs
  have hVu : IsUnit (covOf X S s).det := hV.det_pos.ne'.isUnit
  have e1 : y - X *ᵥ t = r + X *ᵥ u := by rw [hr, hu, ownLeft, mulVec_sub]; abel
  have e2 : (covOf X S s)⁻¹ *ᵥ r = s⁻¹ • r := by
    have h1 : covOf X S s *ᵥ (s⁻¹ • r) = r := by
      unfold covOf
      rw [mulVec_smul, add_mulVec, ← mulVec_mulVec, ownLeft_across hX, mulVec_zero, zero_add, smul_mulVec, one_mulVec, smul_smul,
        inv_mul_cancel₀ hs.ne', one_smul]
    calc (covOf X S s)⁻¹ *ᵥ r = (covOf X S s)⁻¹ *ᵥ (covOf X S s *ᵥ (s⁻¹ • r)) := by rw [h1]
      _ = s⁻¹ • r := by rw [mulVec_mulVec, nonsing_inv_mul _ hVu, one_mulVec]
  have hsymm : (covOf X S s)⁻¹ᵀ = (covOf X S s)⁻¹ := by have := hV.inv.1; simpa [IsHermitian] using this
  have e3 : (X *ᵥ u) ⬝ᵥ r = 0 := by
    rw [dotProduct_comm, dotProduct_mulVec, ← mulVec_transpose, ownLeft_across hX, zero_dotProduct]
  have e4 : r ⬝ᵥ ((covOf X S s)⁻¹ *ᵥ (X *ᵥ u)) = 0 := by
    rw [dotProduct_mulVec, ← mulVec_transpose, hsymm, e2, smul_dotProduct, dotProduct_comm, e3, smul_zero]
  have e5 : 0 ≤ (X *ᵥ u) ⬝ᵥ ((covOf X S s)⁻¹ *ᵥ (X *ᵥ u)) := by
    simpa using hV.inv.posSemidef.dotProduct_mulVec_nonneg (X *ᵥ u)
  rw [e1, mulVec_add, add_dotProduct, dotProduct_add, dotProduct_add, e2, e4, dotProduct_smul, dotProduct_smul, e3, smul_zero]
  simp only [smul_eq_mul]
  rw [div_eq_inv_mul]
  linarith

end Surpyval.DegradationReml

#print axioms Surpyval.DegradationReml.info_unit
#print axioms Surpyval.DegradationReml.det_unit
#print axioms Surpyval.DegradationReml.quad_unit
