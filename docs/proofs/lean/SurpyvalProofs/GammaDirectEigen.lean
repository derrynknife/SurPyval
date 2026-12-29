import Mathlib

/-!
# A symmetric matrix with its eigenvalues held away from 0, inverted

For Theorem 2 (ii) of `docs/proofs/gamma_direct.rst`. `regInv ε T` is the inverse of the matrix with the eigenvectors of the symmetric `T` and the eigenvalues `max(|w_i|, ε)`. It is between `1 / max(‖T‖, ε)` and `1 / ε` (`regInv_low`, `regInv_high`), and it is
the inverse of `T` where every `w_i` is above `ε` (`regInv_inv`), which holds where `⟨T v, v⟩ ≥ m |v|²`, `m > ε` (`eigen_low`).
-/

open Set Filter Topology Module

namespace Surpyval.GammaDirectEigen

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]

local notation "⟪" x ", " y "⟫" => inner ℝ x y

/-- An orthonormal basis of eigenvectors of a symmetric matrix. -/
noncomputable def vec (T : E →ₗ[ℝ] E) (hT : T.IsSymmetric) : OrthonormalBasis (Fin (finrank ℝ E)) ℝ E := hT.eigenvectorBasis rfl

/-- Its eigenvalues, `w_i`. -/
noncomputable def val (T : E →ₗ[ℝ] E) (hT : T.IsSymmetric) (i : Fin (finrank ℝ E)) : ℝ := hT.eigenvalues rfl i

lemma apply_vec (T : E →ₗ[ℝ] E) (hT : T.IsSymmetric) (i : Fin (finrank ℝ E)) : T (vec T hT i) = val T hT i • vec T hT i := hT.apply_eigenvectorBasis rfl i

/-- The matrix with the same eigenvectors and the eigenvalues `max(|w_i|, ε)`, inverted. -/
noncomputable def regInv (ε : ℝ) (T : E →ₗ[ℝ] E) (hT : T.IsSymmetric) : E →ₗ[ℝ] E where
  toFun v := ∑ i, ((max |val T hT i| ε)⁻¹ * ⟪vec T hT i, v⟫) • vec T hT i
  map_add' v w := by simp only [inner_add_right, mul_add, add_smul, Finset.sum_add_distrib]
  map_smul' x v := by
    simp only [inner_smul_right, RingHom.id_apply, Finset.smul_sum, smul_smul]
    exact Finset.sum_congr rfl fun i _ => by congr 1; ring

variable {ε : ℝ} {T : E →ₗ[ℝ] E} {hT : T.IsSymmetric}

lemma coord (v : E) (i : Fin (finrank ℝ E)) : ⟪vec T hT i, regInv ε T hT v⟫ = (max |val T hT i| ε)⁻¹ * ⟪vec T hT i, v⟫ := by
  show ⟪vec T hT i, ∑ j, ((max |val T hT j| ε)⁻¹ * ⟪vec T hT j, v⟫) • vec T hT j⟫ = _
  rw [(vec T hT).orthonormal.inner_right_fintype]

lemma norm_sq (v : E) : ‖v‖ ^ 2 = ∑ i, ⟪vec T hT i, v⟫ ^ 2 := by
  have := (vec T hT).sum_sq_norm_inner_right v
  simpa using this.symm

lemma inner_reg (v : E) : ⟪v, regInv ε T hT v⟫ = ∑ i, (max |val T hT i| ε)⁻¹ * ⟪vec T hT i, v⟫ ^ 2 := by
  rw [← (vec T hT).sum_inner_mul_inner v (regInv ε T hT v)]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [coord, real_inner_comm]; ring

/-- An eigenvalue is at most the norm. -/
lemma val_le {M : ℝ} (hM : ∀ v, ‖T v‖ ≤ M * ‖v‖) (i : Fin (finrank ℝ E)) : |val T hT i| ≤ M := by
  have h := hM (vec T hT i)
  rw [apply_vec, norm_smul, (vec T hT).norm_eq_one, mul_one, mul_one, Real.norm_eq_abs] at h
  exact h

lemma regInv_low (hε : 0 < ε) {M : ℝ} (hM : ∀ v, ‖T v‖ ≤ M * ‖v‖) (v : E) : (max M ε)⁻¹ * ‖v‖ ^ 2 ≤ ⟪v, regInv ε T hT v⟫ := by
  rw [inner_reg, norm_sq (T := T) (hT := hT) v, Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
  exact inv_anti₀ (lt_max_of_lt_right hε) (max_le_max (val_le hM i) le_rfl)

lemma regInv_high (hε : 0 < ε) (v : E) : ‖regInv ε T hT v‖ ≤ ε⁻¹ * ‖v‖ := by
  have : ‖regInv ε T hT v‖ ^ 2 ≤ (ε⁻¹ * ‖v‖) ^ 2 := by
    rw [norm_sq (T := T) (hT := hT), mul_pow, norm_sq (T := T) (hT := hT) v, Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [coord, mul_pow]
    have a : (max |val T hT i| ε)⁻¹ ≤ ε⁻¹ := inv_anti₀ hε (le_max_right _ _)
    have b : 0 ≤ (max |val T hT i| ε)⁻¹ := inv_nonneg.2 (hε.le.trans (le_max_right _ _))
    exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ b a 2) (sq_nonneg _)
  exact (sq_le_sq₀ (norm_nonneg _) (by positivity)).1 this

/-- Where every eigenvalue is above `ε` it is the inverse. -/
lemma regInv_inv (h : ∀ i, ε < val T hT i) (hε : 0 < ε) (v : E) : T (regInv ε T hT v) = v := by
  show T (∑ i, ((max |val T hT i| ε)⁻¹ * ⟪vec T hT i, v⟫) • vec T hT i) = v
  rw [map_sum]
  have : ∀ i, T (((max |val T hT i| ε)⁻¹ * ⟪vec T hT i, v⟫) • vec T hT i) = ⟪vec T hT i, v⟫ • vec T hT i := fun i => by
    have p := hε.trans (h i)
    rw [map_smul, apply_vec, smul_smul, abs_of_pos p, max_eq_left (h i).le]
    congr 1; field_simp
  simp only [this]
  exact (vec T hT).sum_repr' v

/-- Every eigenvalue is at least `m` if `⟨T v, v⟩ ≥ m |v|²`. -/
lemma eigen_low {m : ℝ} (h : ∀ v, m * ‖v‖ ^ 2 ≤ ⟪T v, v⟫) (i : Fin (finrank ℝ E)) : m ≤ val T hT i := by
  have := h (vec T hT i)
  rw [apply_vec, inner_smul_left, real_inner_self_eq_norm_sq, (vec T hT).norm_eq_one] at this
  simpa using this

/-- And `⟨T v, v⟩ ≥ m |v|²` if every eigenvalue is at least `m`. -/
lemma low_of_eigen {m : ℝ} (h : ∀ i, m ≤ val T hT i) (v : E) : m * ‖v‖ ^ 2 ≤ ⟪T v, v⟫ := by
  have e : ⟪T v, v⟫ = ∑ i, val T hT i * ⟪vec T hT i, v⟫ ^ 2 := by
    rw [← (vec T hT).sum_inner_mul_inner (T v) v]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [hT v (vec T hT i), apply_vec, inner_smul_right, real_inner_comm]; ring
  rw [e, norm_sq (T := T) (hT := hT) v, Finset.mul_sum]
  exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (h i) (sq_nonneg _)

/-- The least eigenvalue is above `ε` with room to spare if all are above it. -/
lemma room (h : ∀ i, ε < val T hT i) : ∃ m, ε < m ∧ ∀ v, m * ‖v‖ ^ 2 ≤ ⟪T v, v⟫ := by
  obtain ⟨m, h1, h2⟩ : ∃ m, ε < m ∧ ∀ i, m ≤ val T hT i := by
    by_cases ne : Nonempty (Fin (finrank ℝ E))
    · obtain ⟨i, hi⟩ := Finite.exists_min (val T hT)
      exact ⟨val T hT i, h i, hi⟩
    · exact ⟨ε + 1, by linarith, fun i => absurd ⟨i⟩ ne⟩
  exact ⟨m, h1, low_of_eigen h2⟩

end Surpyval.GammaDirectEigen
