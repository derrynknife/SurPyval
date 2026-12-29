import SurpyvalProofs.DegradationRemlExists

/-!
# The population of the paths (REML): readings without noise

The remark under Theorem 17 of `degradation_joint.rst`, on which a refusal rests: where every reading is on its unit's own best path
(`R = 0`) and there are degrees of freedom, the restricted likelihood has no upper limit.
-/

open Matrix Filter Topology Set

namespace Surpyval.DegradationRemlNone

open Surpyval.DegradationReml Surpyval.DegradationRemlBest Surpyval.DegradationRemlExists

variable {υ π κ : Type*} [Fintype υ] [DecidableEq υ] [Fintype π] [DecidableEq π] [Fintype κ] [DecidableEq κ]
  {ν : υ → Type*} [∀ i, Fintype (ν i)] [∀ i, DecidableEq (ν i)]
  {X : ∀ i, Matrix (ν i) π ℝ} {y : ∀ i, ν i → ℝ} {z : υ → κ → ℝ}

lemma invAt {n : Type*} [Fintype n] [DecidableEq n] {f : ℝ → Matrix n n ℝ} (hf : Continuous f) (h0 : (f 0).det ≠ 0) :
    ContinuousAt (fun s => (f s)⁻¹) 0 := by
  have : (fun s => (f s)⁻¹) = fun s => (f s).det⁻¹ • (f s).adjugate := funext fun s => by rw [inv_def, Ring.inverse_eq_inv]
  rw [this]
  exact (hf.matrix_det.continuousAt.inv₀ h0).smul hf.matrix_adjugate.continuousAt

/-- **Under Theorem 17 (`R = 0`)** of degradation_joint.rst. With `Σ` the unit matrix and `s → 0` the likelihood rises without end. -/
theorem reml_no_limit (hX : ∀ i, Function.Injective (X i).mulVec) (hz : ∀ c : κ → ℝ, (∀ i, z i ⬝ᵥ c = 0) → c = 0)
    (hR : ownSquares X y = 0) (hf : 0 < freeOf π ν) :
    Tendsto (fun s : ℝ => remlCost X y z (s, 1)) (𝓝[>] 0) atBot := by
  have hPSD : (1 : Matrix π π ℝ).PosSemidef := PosSemidef.one
  -- the readings are on the own best paths
  have hy : ∀ i, ∃ t : π → ℝ, y i = X i *ᵥ t := fun i => by
    have h1 : ownLeft (X i) (y i) ⬝ᵥ ownLeft (X i) (y i) = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun i _ => by
        simpa [dotProduct] using Finset.sum_nonneg fun j (_ : j ∈ Finset.univ) => mul_self_nonneg (ownLeft (X i) (y i) j)).1 hR i
        (Finset.mem_univ i)
    have h2 : ownLeft (X i) (y i) = 0 := dotProduct_self_eq_zero.1 h1
    exact ⟨_, sub_eq_zero.1 h2⟩
  choose t ht using hy
  -- the covariances of the own best paths go on to `s = 0`
  let W : υ → ℝ → Matrix π π ℝ := fun i s => pathCov (X i) 1 s
  have hWc : ∀ i, Continuous (W i) := fun i => by
    show Continuous fun s : ℝ => (1 : Matrix π π ℝ) + s • ((X i)ᵀ * X i)⁻¹
    fun_prop
  have hW : ∀ i, ∀ s, 0 ≤ s → (W i s).PosDef := fun i s hs => by
    show ((1 : Matrix π π ℝ) + s • ((X i)ᵀ * X i)⁻¹).PosDef
    exact PosDef.one.add_posSemidef ((gram_posDef (hX i)).inv.posSemidef.smul hs)
  let 𝕎 : ℝ → Matrix (π × υ) (π × υ) ℝ := fun s => allPaths fun i => W i s
  have h𝕎c : Continuous 𝕎 := by
    refine continuous_matrix fun a b => ?_
    show Continuous fun s => blockDiagonal (fun i => W i s) a b
    simp only [blockDiagonal_apply]
    split_ifs
    · exact (hWc a.2).matrix_elem a.1 b.1
    · exact continuous_const
  have h𝕎 : ∀ s, 0 ≤ s → (𝕎 s).PosDef := fun s hs => blocks_posDef fun i => hW i s hs
  let I : ℝ → Matrix (κ × π) (κ × π) ℝ := fun s => (allMeans π z)ᵀ * (𝕎 s)⁻¹ * allMeans π z
  have hI : ∀ s, 0 < s → info X z 1 s = I s := fun s hs => info_eq hX hPSD hs
  have hinj : Function.Injective (allMeans π z).mulVec := fun a b hab => by
    ext ⟨k, c⟩
    have h1 : (fun k => (a - b) (k, c)) = 0 := hz _ fun i => by
      have h2 := congrFun (sub_eq_zero.2 hab) (c, i)
      rw [← mulVec_sub] at h2
      simp only [mulVec, dotProduct, allMeans, Fintype.sum_prod_type, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ,
        ite_true, Pi.zero_apply] at h2
      exact h2
    have := congrFun h1 k
    simpa [sub_eq_zero] using this
  have hIpos : ∀ s, 0 ≤ s → (I s).PosDef := fun s hs => by
    have := (h𝕎 s hs).inv.conjTranspose_mul_mul_same hinj
    simpa using this
  have hIc : ContinuousAt I 0 := by
    have h1 := invAt h𝕎c (h𝕎 0 le_rfl).det_pos.ne'
    have h2 : Continuous fun V : Matrix (π × υ) (π × υ) ℝ => (allMeans π z)ᵀ * V * allMeans π z := by fun_prop
    exact h2.continuousAt.comp h1
  -- what is left beside `f log s` has a limit
  let g : ℝ → ℝ := fun s => (∑ i, (Real.log (W i s).det + Real.log ((X i)ᵀ * X i).det)) + Real.log (I s).det
    + ∑ i, t i ⬝ᵥ ((W i s)⁻¹ *ᵥ t i)
  have hg : ContinuousAt g 0 := by
    refine ((tendsto_finsetSum _ fun i _ => ?_).add ?_).add (tendsto_finsetSum _ fun i _ => ?_)
    · exact ((hWc i).matrix_det.continuousAt.log (hW i 0 le_rfl).det_pos.ne').add continuousAt_const
    · have h2 : Continuous fun V : Matrix (κ × π) (κ × π) ℝ => V.det := continuous_id.matrix_det
      exact (h2.continuousAt.comp hIc).log (hIpos 0 le_rfl).det_pos.ne'
    · have h1 := invAt (hWc i) (hW i 0 le_rfl).det_pos.ne'
      have h2 : Continuous fun V : Matrix π π ℝ => t i ⬝ᵥ (V *ᵥ t i) :=
        continuous_const.dotProduct (continuous_id.matrix_mulVec continuous_const)
      exact h2.continuousAt.comp h1
  have hle : ∀ s, 0 < s → remlCost X y z (s, 1) ≤ freeOf π ν * Real.log s + g s := by
    intro s hs
    have h2 : ∀ i, Real.log (covOf (X i) 1 s).det = ((Fintype.card (ν i) : ℝ) - Fintype.card π) * Real.log s
        + (Real.log (W i s).det + Real.log ((X i)ᵀ * X i).det) := by
      intro i
      have h3 := congrArg Real.log (det_unit (X := X i) (S := 1) (hX i) hs)
      have p1 := (cov_posDef (X i) hPSD hs).det_pos
      have p2 := (pathCov_posDef (hX i) hPSD hs).det_pos
      have p3 := (gram_posDef (hX i)).det_pos
      rw [Real.log_mul p1.ne' (by positivity), Real.log_mul (by positivity) (mul_pos p2 p3).ne', Real.log_mul p2.ne' p3.ne',
        Real.log_pow, Real.log_pow] at h3
      show _ = _ + (Real.log (pathCov (X i) 1 s).det + _)
      linarith
    have h3 : ∀ i, y i ⬝ᵥ ((covOf (X i) 1 s)⁻¹ *ᵥ y i) = t i ⬝ᵥ ((W i s)⁻¹ *ᵥ t i) := by
      intro i
      show _ = t i ⬝ᵥ ((pathCov (X i) 1 s)⁻¹ *ᵥ t i)
      have h5 : ((X i)ᵀ * (covOf (X i) 1 s)⁻¹ * X i) *ᵥ t i = (X i)ᵀ *ᵥ ((covOf (X i) 1 s)⁻¹ *ᵥ (X i *ᵥ t i)) := by
        simp only [mulVec_mulVec, Matrix.mul_assoc]
      rw [← info_unit (hX i) hPSD hs, h5, dotProduct_mulVec (t i), vecMul_transpose, ← ht i]
    have h4 : 0 ≤ score X y z 1 s ⬝ᵥ ((info X z 1 s)⁻¹ *ᵥ score X y z 1 s) := by
      rw [hI s hs]; simpa using (hIpos s hs.le).inv.posSemidef.dotProduct_mulVec_nonneg (score X y z 1 s)
    rw [hI s hs] at h4
    unfold remlCost
    simp only
    rw [Finset.sum_congr rfl fun i _ => h2 i, Finset.sum_add_distrib, ← Finset.sum_mul, Finset.sum_congr rfl fun i _ => h3 i, hI s hs]
    have e : freeOf π ν = ∑ i, ((Fintype.card (ν i) : ℝ) - Fintype.card π) := rfl
    simp only [g]
    rw [← e]
    linarith
  have hlim : Tendsto (fun s : ℝ => freeOf π ν * Real.log s + g s) (𝓝[>] 0) atBot :=
    (Real.tendsto_log_nhdsGT_zero.const_mul_atBot hf).atBot_add (hg.tendsto.mono_left nhdsWithin_le_nhds)
  exact tendsto_atBot_mono' _ (by filter_upwards [self_mem_nhdsWithin] with s hs using hle s hs) hlim

end Surpyval.DegradationRemlNone

#print axioms Surpyval.DegradationRemlNone.reml_no_limit
