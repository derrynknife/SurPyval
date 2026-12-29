import SurpyvalProofs.DegradationReml
import SurpyvalProofs.GeneralBest

/-!
# The population of the paths (REML): there is a best answer

Theorem 17 of `degradation_joint.rst`, for the restricted likelihood as SurPyval works it out: the logs of the determinants of the covariances
and of the information on the fixed effects, and the squares about the best fixed effects.
-/

open Matrix Filter Topology Set

namespace Surpyval.DegradationRemlBest

open Surpyval.DegradationDeterminants Surpyval.DegradationReml Surpyval.GeneralBest Surpyval.DegradationInequalities

variable {υ π κ : Type*} [Fintype υ] [DecidableEq υ] [Fintype π] [DecidableEq π] [Fintype κ] [DecidableEq κ]
  {ν : υ → Type*} [∀ i, Fintype (ν i)] [∀ i, DecidableEq (ν i)]

/-- What takes the coefficients `Γ` to the mean `Γ z` of a unit's parameters. -/
def meanOfUnit (π : Type*) [DecidableEq π] (z : κ → ℝ) : Matrix π (κ × π) ℝ := fun a k => if a = k.2 then z k.1 else 0

/-- The information on the fixed effects, `∑ A i' V i⁻¹ A i`, `A i = X i D i`. -/
noncomputable def info (X : ∀ i, Matrix (ν i) π ℝ) (z : υ → κ → ℝ) (S : Matrix π π ℝ) (s : ℝ) : Matrix (κ × π) (κ × π) ℝ :=
  ∑ i, (X i * meanOfUnit π (z i))ᵀ * (covOf (X i) S s)⁻¹ * (X i * meanOfUnit π (z i))

/-- `∑ A i' V i⁻¹ y i`. -/
noncomputable def score (X : ∀ i, Matrix (ν i) π ℝ) (y : ∀ i, ν i → ℝ) (z : υ → κ → ℝ) (S : Matrix π π ℝ) (s : ℝ) :
    κ × π → ℝ := ∑ i, (X i * meanOfUnit π (z i))ᵀ *ᵥ ((covOf (X i) S s)⁻¹ *ᵥ y i)

/-- Minus twice the restricted log-likelihood, but for a constant, at the noise variance `s` and the covariance `S`. -/
noncomputable def remlCost (X : ∀ i, Matrix (ν i) π ℝ) (y : ∀ i, ν i → ℝ) (z : υ → κ → ℝ) (p : ℝ × Matrix π π ℝ) : ℝ :=
  (∑ i, Real.log (covOf (X i) p.2 p.1).det) + Real.log (info X z p.2 p.1).det
    + ((∑ i, y i ⬝ᵥ ((covOf (X i) p.2 p.1)⁻¹ *ᵥ y i)) - score X y z p.2 p.1 ⬝ᵥ ((info X z p.2 p.1)⁻¹ *ᵥ score X y z p.2 p.1))

/-- The noise variance is above 0, and the covariance is one, singular ones included. -/
def Covariances (π : Type*) [Fintype π] : Set (ℝ × Matrix π π ℝ) := {p | 0 < p.1 ∧ p.2.PosSemidef}

/-- `R`, the squares about each unit's own best path. -/
noncomputable def ownSquares (X : ∀ i, Matrix (ν i) π ℝ) (y : ∀ i, ν i → ℝ) : ℝ := ∑ i, ownLeft (X i) (y i) ⬝ᵥ ownLeft (X i) (y i)

variable {X : ∀ i, Matrix (ν i) π ℝ} {y : ∀ i, ν i → ℝ} {z : υ → κ → ℝ} {S : Matrix π π ℝ} {s : ℝ}

/-- The covariances of all own best paths, in one matrix. -/
noncomputable def allPaths (W : υ → Matrix π π ℝ) : Matrix (π × υ) (π × υ) ℝ := blockDiagonal W

/-- The means of all units' parameters, in one matrix. -/
def allMeans (π : Type*) [DecidableEq π] (z : υ → κ → ℝ) : Matrix (π × υ) (κ × π) ℝ := fun a k => if a.1 = k.2 then z a.2 k.1 else 0

omit [DecidableEq π] in
lemma blocks_posDef {W : υ → Matrix π π ℝ} (h : ∀ i, (W i).PosDef) : (allPaths W).PosDef := by
  refine PosDef.of_dotProduct_mulVec_pos ?_ fun x hx => ?_
  · unfold allPaths IsHermitian
    rw [blockDiagonal_conjTranspose]; congr 1; funext i; exact (h i).1
  · have e : star x ⬝ᵥ (allPaths W *ᵥ x) = ∑ i, star (fun a => x (a, i)) ⬝ᵥ (W i *ᵥ fun a => x (a, i)) := by
      simp only [dotProduct, mulVec, allPaths, blockDiagonal_apply, Fintype.sum_prod_type, Pi.star_apply]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun a _ => ?_
      congr 1
      refine Finset.sum_congr rfl fun b _ => ?_
      simp [ite_mul]
    rw [e]
    obtain ⟨⟨a, j⟩, haj⟩ := Function.ne_iff.1 hx
    refine Finset.sum_pos' (fun i _ => (h i).posSemidef.dotProduct_mulVec_nonneg _) ⟨j, Finset.mem_univ j, ?_⟩
    exact (h j).dotProduct_mulVec_pos fun h0 => haj (congrFun h0 a)

omit [Fintype κ] [DecidableEq κ] in
/-- The information in terms of the own best paths. -/
lemma info_eq (hX : ∀ i, Function.Injective (X i).mulVec) (hS : S.PosSemidef) (hs : 0 < s) :
    info X z S s = (allMeans π z)ᵀ * (allPaths fun i => pathCov (X i) S s)⁻¹ * allMeans π z := by
  have hW : ∀ i, (pathCov (X i) S s).PosDef := fun i => pathCov_posDef (hX i) hS hs
  have hinv : (allPaths fun i => pathCov (X i) S s)⁻¹ = allPaths fun i => (pathCov (X i) S s)⁻¹ := by
    refine inv_eq_left_inv ?_
    unfold allPaths
    rw [← blockDiagonal_mul, ← blockDiagonal_one]
    congr 1; funext i
    exact nonsing_inv_mul _ (hW i).det_pos.ne'.isUnit
  have h1 : info X z S s = ∑ i, (meanOfUnit π (z i))ᵀ * (pathCov (X i) S s)⁻¹ * meanOfUnit π (z i) := by
    unfold info
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [transpose_mul, ← info_unit (hX i) hS hs]
    simp only [Matrix.mul_assoc]
  rw [h1, hinv]
  ext k l
  simp only [Matrix.sum_apply, Matrix.mul_apply, transpose_apply, allMeans, meanOfUnit, allPaths, blockDiagonal_apply,
    Fintype.sum_prod_type]
  simp only [ite_mul, zero_mul, mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  rw [Finset.sum_comm]
  simp only [Finset.sum_ite_eq', Finset.mem_univ, ite_true]

/-- At one and the same covariance `W` for all units. -/
lemma dets_same {W : Matrix π π ℝ} (hW : W.PosDef) (z : υ → κ → ℝ) :
    (allPaths fun _ : υ => W).det * ((allMeans π z)ᵀ * (allPaths fun _ : υ => W)⁻¹ * allMeans π z).det
      = W.det ^ Fintype.card υ * ((Matrix.of z)ᵀ * Matrix.of z).det ^ Fintype.card π * W⁻¹.det ^ Fintype.card κ := by
  have hinv : (allPaths fun _ : υ => W)⁻¹ = allPaths fun _ : υ => W⁻¹ := by
    refine inv_eq_left_inv ?_
    unfold allPaths
    rw [← blockDiagonal_mul, ← blockDiagonal_one]
    congr 1; funext i
    exact nonsing_inv_mul _ hW.det_pos.ne'.isUnit
  have e : (allMeans π z)ᵀ * (allPaths fun _ : υ => W⁻¹) * allMeans π z = Matrix.kronecker ((Matrix.of z)ᵀ * Matrix.of z) W⁻¹ := by
    ext k l
    simp only [Matrix.mul_apply, transpose_apply, allMeans, allPaths, blockDiagonal_apply, Fintype.sum_prod_type,
      Matrix.kronecker, kroneckerMap_apply, Matrix.of_apply]
    simp only [ite_mul, zero_mul, mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    rw [Finset.sum_comm]
    simp only [Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [hinv, e]
  unfold allPaths
  rw [det_blockDiagonal, Finset.prod_const, Finset.card_univ]
  have := det_kronecker ((Matrix.of z)ᵀ * Matrix.of z) W⁻¹
  rw [show (Matrix.kronecker ((Matrix.of z)ᵀ * Matrix.of z) W⁻¹).det = _ from this]
  ring

/-- A positive definite matrix is at least a multiple of the unit matrix. -/
lemma least_eigen {G : Matrix π π ℝ} (hG : G.PosDef) : ∃ η : ℝ, 0 < η ∧ ∀ η' : ℝ, η' ≤ η → (G - η' • (1 : Matrix π π ℝ)).PosSemidef := by
  have hq : ∀ d : π → ℝ, 0 ≤ d ⬝ᵥ (G *ᵥ d) := fun d => by simpa using hG.posSemidef.dotProduct_mulVec_nonneg d
  obtain ⟨m, hm, h⟩ := least_multiple_of_norm (V := π → ℝ) (h := fun d => Real.sqrt (d ⬝ᵥ (G *ᵥ d)))
    (Real.continuous_sqrt.comp (by unfold dotProduct mulVec dotProduct; fun_prop)) (fun r d hr => by
      rw [mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul, ← mul_assoc, Real.sqrt_mul (mul_self_nonneg r),
        Real.sqrt_mul_self hr]) (fun d hd => Real.sqrt_pos.2 (by simpa using hG.dotProduct_mulVec_pos hd))
  have hp : (0 : ℝ) < Fintype.card π + 1 := by positivity
  refine ⟨m ^ 2 / (Fintype.card π + 1), by positivity, fun η' hη' => PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun d => ?_⟩
  · have h1 : (η' • (1 : Matrix π π ℝ)).IsHermitian := by simp [IsHermitian]
    exact hG.1.sub h1
  · have h1 := h d
    have h2 : (m * ‖d‖) ^ 2 ≤ d ⬝ᵥ (G *ᵥ d) := by
      rw [← Real.sq_sqrt (hq d)]; exact pow_le_pow_left₀ (by positivity) h1 2
    have h3 : d ⬝ᵥ d ≤ (Fintype.card π + 1) * ‖d‖ ^ 2 := by
      have : d ⬝ᵥ d ≤ ∑ _a : π, ‖d‖ ^ 2 := Finset.sum_le_sum fun a _ => by
        have := norm_le_pi_norm d a
        rw [← sq, ← sq_abs (d a)]; exact pow_le_pow_left₀ (abs_nonneg _) this 2
      rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at this
      nlinarith [sq_nonneg ‖d‖]
    have h4 : η' * (d ⬝ᵥ d) ≤ (m * ‖d‖) ^ 2 := by
      have h5 : 0 ≤ d ⬝ᵥ d := by have := Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => mul_self_nonneg (d i); simpa [dotProduct] using this
      calc η' * (d ⬝ᵥ d) ≤ m ^ 2 / (Fintype.card π + 1) * (d ⬝ᵥ d) := mul_le_mul_of_nonneg_right hη' h5
        _ ≤ m ^ 2 / (Fintype.card π + 1) * ((Fintype.card π + 1) * ‖d‖ ^ 2) := mul_le_mul_of_nonneg_left h3 (by positivity)
        _ = (m * ‖d‖) ^ 2 := by field_simp
    have e : star d ⬝ᵥ ((G - η' • (1 : Matrix π π ℝ)) *ᵥ d) = d ⬝ᵥ (G *ᵥ d) - η' * (d ⬝ᵥ d) := by
      rw [sub_mulVec, dotProduct_sub, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul]; simp
    rw [e]; linarith

/-- The covariances' part of the cost, from below. -/
lemma dets_ge (hX : ∀ i, Function.Injective (X i).mulVec) (hz : ∀ c : κ → ℝ, (∀ i, z i ⬝ᵥ c = 0) → c = 0) :
    ∃ η : ℝ, 0 < η ∧ ∃ c₀ : ℝ, ∀ s S, 0 < s → S.PosSemidef →
      0 < (info X z S s).det ∧
      ((Fintype.card υ : ℝ) - Fintype.card κ) * Real.log (S + (s * η) • (1 : Matrix π π ℝ)).det + c₀
        ≤ (∑ i, Real.log (pathCov (X i) S s).det) + Real.log (info X z S s).det := by
  -- one `η` for all units
  obtain ⟨η, hη, hηi⟩ : ∃ η : ℝ, 0 < η ∧ ∀ i, (((X i)ᵀ * X i)⁻¹ - η • (1 : Matrix π π ℝ)).PosSemidef := by
    choose e he h using fun i => least_eigen (gram_posDef (hX i)).inv
    rcases isEmpty_or_nonempty υ with hυ | hυ
    · exact ⟨1, one_pos, fun i => isEmptyElim i⟩
    · obtain ⟨j, hj⟩ := Finite.exists_min e
      exact ⟨e j, he j, fun i => h i _ (hj i)⟩
  have hZ : ((Matrix.of z)ᵀ * Matrix.of z).PosDef := gram_posDef fun a b hab => by
    refine sub_eq_zero.1 (hz _ fun i => ?_)
    have := congrFun hab i
    rw [dotProduct_sub]; exact sub_eq_zero.2 this
  refine ⟨η, hη, Real.log (((Matrix.of z)ᵀ * Matrix.of z).det ^ Fintype.card π), fun s S hs hS => ?_⟩
  have hW : ∀ i, (pathCov (X i) S s).PosDef := fun i => pathCov_posDef (hX i) hS hs
  set W₀ := S + (s * η) • (1 : Matrix π π ℝ) with hW₀
  have hW0 : W₀.PosDef := PosDef.posSemidef_add hS (PosDef.one.smul (mul_pos hs hη))
  have hdiff : (allPaths (fun i => pathCov (X i) S s) - allPaths fun _ : υ => W₀).PosSemidef := by
    unfold allPaths
    rw [← blockDiagonal_sub]
    refine PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun x => ?_
    · unfold IsHermitian
      rw [blockDiagonal_conjTranspose]; congr 1; funext i
      simp only [Pi.sub_apply]; exact ((hW i).1.sub hW0.1)
    · have e : star x ⬝ᵥ (blockDiagonal ((fun i => pathCov (X i) S s) - fun _ : υ => W₀) *ᵥ x)
          = ∑ i, star (fun a => x (a, i)) ⬝ᵥ ((pathCov (X i) S s - W₀) *ᵥ fun a => x (a, i)) := by
        simp only [dotProduct, mulVec, blockDiagonal_apply, Fintype.sum_prod_type, Pi.star_apply]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun a _ => ?_
        congr 1
        refine Finset.sum_congr rfl fun b _ => ?_
        simp [ite_mul]
      rw [e]
      refine Finset.sum_nonneg fun i _ => ?_
      have h1 : pathCov (X i) S s - W₀ = s • (((X i)ᵀ * X i)⁻¹ - η • (1 : Matrix π π ℝ)) := by
        rw [hW₀, pathCov, smul_sub, smul_smul]; abel
      rw [h1]
      exact ((hηi i).smul hs.le).dotProduct_mulVec_nonneg _
  have key := restricted_det_le (blocks_posDef fun _ : υ => hW0) hdiff (allMeans π z)
  rw [dets_same hW0, ← info_eq hX hS hs] at key
  have hd0 : 0 < W₀.det := hW0.det_pos
  have hzd := hZ.det_pos
  have hinv : W₀⁻¹.det = W₀.det⁻¹ := det_nonsing_inv W₀ |>.trans (Ring.inverse_eq_inv _)
  have hall : (allPaths fun i => pathCov (X i) S s).det = ∏ i, (pathCov (X i) S s).det := det_blockDiagonal _
  have hprod : 0 < ∏ i, (pathCov (X i) S s).det := Finset.prod_pos fun i _ => (hW i).det_pos
  rw [hall, hinv] at key
  have hleft : 0 < W₀.det ^ Fintype.card υ * ((Matrix.of z)ᵀ * Matrix.of z).det ^ Fintype.card π * W₀.det⁻¹ ^ Fintype.card κ := by
    positivity
  have hinfo : 0 < (info X z S s).det := pos_of_mul_pos_right (hleft.trans_le key) hprod.le
  refine ⟨hinfo, ?_⟩
  have h2 := Real.log_le_log hleft key
  rw [Real.log_mul (by positivity) (by positivity), Real.log_mul (by positivity) (by positivity), Real.log_pow, Real.log_pow,
    Real.log_pow, Real.log_inv, Real.log_mul hprod.ne' hinfo.ne', Real.log_prod fun i _ => (hW i).det_pos.ne'] at h2
  rw [Real.log_pow]
  linarith

end Surpyval.DegradationRemlBest

#print axioms Surpyval.DegradationRemlBest.dets_ge
