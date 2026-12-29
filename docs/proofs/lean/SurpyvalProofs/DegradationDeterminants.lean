import Mathlib

/-!
# Determinants of covariances

For Theorem 17 of `degradation_joint.rst`, and for others: a determinant grows with the covariance, and so does `|W| |D' W⁻¹ D|`, the
part of a restricted likelihood that has the covariances alone.
-/

open Matrix Filter Topology
open scoped MatrixOrder Matrix.Norms.L2Operator

namespace Surpyval.DegradationDeterminants

variable {n k : Type*} [Fintype n] [DecidableEq n] [Fintype k] [DecidableEq k]

/-- `det (1 + E) ≥ 1 + trace E` for `E` with no negative variance. -/
lemma one_add_trace_le {E : Matrix n n ℝ} (hE : E.PosSemidef) : 1 + E.trace ≤ (1 + E).det := by
  have hU := hE.1.spectral_theorem
  set U := hE.1.eigenvectorUnitary
  set l := hE.1.eigenvalues
  have hl : ∀ i, 0 ≤ l i := hE.eigenvalues_nonneg
  have e1 : (1 + E).det = ∏ i, (1 + l i) := by
    have h1 : 1 + E = (U : Matrix n n ℝ) * diagonal (fun i => 1 + l i) * (star U : Matrix n n ℝ) := by
      have h2 : diagonal (fun i => 1 + l i) = (1 : Matrix n n ℝ) + diagonal l := by
        rw [← diagonal_one, diagonal_add]
      rw [h2, Matrix.mul_add, Matrix.add_mul, Matrix.mul_one]
      have h3 : (U : Matrix n n ℝ) * (star U : Matrix n n ℝ) = 1 := Unitary.coe_mul_star_self U
      rw [h3]
      congr 1
    rw [h1, det_mul, det_mul, mul_right_comm, ← det_mul, det_diagonal]
    have h3 : (U : Matrix n n ℝ) * (star U : Matrix n n ℝ) = 1 := Unitary.coe_mul_star_self U
    rw [h3, det_one, one_mul]
  have e2 : E.trace = ∑ i, l i := by
    have := hE.1.trace_eq_sum_eigenvalues
    simpa using this
  rw [e1, e2]
  -- the product of `1 + l i` is at least 1 and their sum
  have : ∀ s : Finset n, 1 + ∑ i ∈ s, l i ≤ ∏ i ∈ s, (1 + l i) := by
    intro s
    induction s using Finset.induction_on with
    | empty => simp
    | insert a s ha ih =>
      rw [Finset.sum_insert ha, Finset.prod_insert ha]
      have h1 : 0 ≤ ∑ i ∈ s, l i := Finset.sum_nonneg fun i _ => hl i
      nlinarith [hl a, mul_le_mul_of_nonneg_left ih (show 0 ≤ 1 + l a by linarith [hl a]), mul_nonneg (hl a) h1]
  exact this _

/-- A larger covariance has a larger determinant. -/
lemma det_le_det {A B : Matrix n n ℝ} (hA : A.PosDef) (h : (B - A).PosSemidef) : A.det ≤ B.det := by
  obtain ⟨C, hC⟩ : ∃ C : Matrix n n ℝ, IsUnit C ∧ A = Cᴴ * C := by
    obtain ⟨C, h2⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.1 hA.posSemidef.nonneg
    refine ⟨C, (Matrix.isUnit_iff_isUnit_det C).2 (isUnit_iff_ne_zero.2 fun h0 => ?_), h2⟩
    have := hA.det_pos
    rw [h2, det_mul, h0, mul_zero] at this
    exact lt_irrefl _ this
  obtain ⟨hu, hAC⟩ := hC
  have hdet : IsUnit C.det := (Matrix.isUnit_iff_isUnit_det C).1 hu
  let E := (C⁻¹)ᴴ * (B - A) * C⁻¹
  have hE : E.PosSemidef := h.conjTranspose_mul_mul_same C⁻¹
  have hB : B = Cᴴ * (1 + E) * C := by
    have h1 : Cᴴ * (C⁻¹)ᴴ = 1 := by rw [← conjTranspose_mul, nonsing_inv_mul C hdet, conjTranspose_one]
    have h2 : C⁻¹ * C = 1 := nonsing_inv_mul C hdet
    have h3 : Cᴴ * E * C = B - A := by
      simp only [E]
      calc Cᴴ * ((C⁻¹)ᴴ * (B - A) * C⁻¹) * C = (Cᴴ * (C⁻¹)ᴴ) * (B - A) * (C⁻¹ * C) := by simp only [Matrix.mul_assoc]
        _ = B - A := by rw [h1, h2, Matrix.one_mul, Matrix.mul_one]
    rw [Matrix.mul_add, Matrix.add_mul, Matrix.mul_one, h3, ← hAC]; abel
  have hdA : A.det = Cᴴ.det * C.det := by rw [hAC, det_mul]
  have hpos : 0 < A.det := hA.det_pos
  have hdB : B.det = A.det * (1 + E).det := by rw [hB, det_mul, det_mul, hdA]; ring
  rw [hdB]
  have h1 := one_add_trace_le hE
  have h2 : 0 ≤ E.trace := hE.trace_nonneg
  nlinarith

/-- `|W| |D' W⁻¹ D|` grows with `W`. -/
theorem restricted_det_le {A B : Matrix n n ℝ} (hA : A.PosDef) (h : (B - A).PosSemidef) (D : Matrix n k ℝ) :
    A.det * (Dᵀ * A⁻¹ * D).det ≤ B.det * (Dᵀ * B⁻¹ * D).det := by
  have hB : B.PosDef := by have := hA.add_posSemidef h; simpa using this
  -- as the limit of `ε ^ k |W + D D' / ε|`
  have form : ∀ {W : Matrix n n ℝ}, W.PosDef → ∀ ε : ℝ, 0 < ε →
      ε ^ Fintype.card k * (W + ε⁻¹ • (D * Dᵀ)).det = W.det * (ε • (1 : Matrix k k ℝ) + Dᵀ * W⁻¹ * D).det := by
    intro W hW ε hε
    have hu : IsUnit W.det := hW.det_pos.ne'.isUnit
    have h1 : W + ε⁻¹ • (D * Dᵀ) = W * (1 + (ε⁻¹ • (W⁻¹ * D)) * Dᵀ) := by
      rw [Matrix.mul_add, Matrix.mul_one, Matrix.smul_mul, Matrix.mul_smul, ← Matrix.mul_assoc, ← Matrix.mul_assoc,
        mul_nonsing_inv W hu, Matrix.one_mul]
    have h2 : ε • (1 : Matrix k k ℝ) + Dᵀ * W⁻¹ * D = ε • (1 + Dᵀ * (ε⁻¹ • (W⁻¹ * D))) := by
      rw [smul_add, Matrix.mul_smul, smul_smul, mul_inv_cancel₀ hε.ne', one_smul, Matrix.mul_assoc]
    rw [h1, det_mul, det_one_add_mul_comm, h2, det_smul]; ring
  have hlim : ∀ W : Matrix n n ℝ, Tendsto (fun ε : ℝ => W.det * (ε • (1 : Matrix k k ℝ) + Dᵀ * W⁻¹ * D).det) (𝓝[>] 0)
      (𝓝 (W.det * (Dᵀ * W⁻¹ * D).det)) := by
    intro W
    have : Continuous fun ε : ℝ => W.det * (ε • (1 : Matrix k k ℝ) + Dᵀ * W⁻¹ * D).det :=
      continuous_const.mul (Continuous.matrix_det (by fun_prop))
    have := (this.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Set.Ioi 0))
    simpa using this
  refine le_of_tendsto_of_tendsto (hlim A) (hlim B) ?_
  filter_upwards [self_mem_nhdsWithin] with ε hε
  have hε : 0 < ε := hε
  rw [← form hA ε hε, ← form hB ε hε]
  refine mul_le_mul_of_nonneg_left (det_le_det ?_ ?_) (by positivity)
  · refine hA.add_posSemidef (PosSemidef.smul ?_ (inv_pos.2 hε).le)
    have := posSemidef_self_mul_conjTranspose D
    simpa using this
  · have e : B + ε⁻¹ • (D * Dᵀ) - (A + ε⁻¹ • (D * Dᵀ)) = B - A := by abel
    rw [e]; exact h

/-- `|Σ + τ I| ≥ τ^p (1 + trace Σ / τ)`. -/
lemma shifted_det_ge {S : Matrix n n ℝ} (hS : S.PosSemidef) {τ : ℝ} (hτ : 0 < τ) :
    τ ^ Fintype.card n * (1 + S.trace / τ) ≤ (S + τ • (1 : Matrix n n ℝ)).det := by
  have h1 : S + τ • (1 : Matrix n n ℝ) = τ • (1 + τ⁻¹ • S) := by
    rw [smul_add, smul_smul, mul_inv_cancel₀ hτ.ne', one_smul]; abel
  rw [h1, det_smul]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  have := one_add_trace_le (hS.smul (inv_pos.2 hτ).le)
  rwa [trace_smul, smul_eq_mul, inv_mul_eq_div] at this

end Surpyval.DegradationDeterminants

#print axioms Surpyval.DegradationDeterminants.restricted_det_le
