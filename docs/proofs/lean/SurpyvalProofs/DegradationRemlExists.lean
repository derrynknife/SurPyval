import SurpyvalProofs.DegradationRemlBest

/-!
# The population of the paths (REML): existence

Theorem 17 of `degradation_joint.rst`.
-/

open Matrix Filter Topology Set

namespace Surpyval.DegradationRemlExists

open Surpyval.DegradationDeterminants Surpyval.DegradationReml Surpyval.DegradationRemlBest Surpyval.GeneralBest

variable {υ π κ : Type*} [Fintype υ] [DecidableEq υ] [Fintype π] [DecidableEq π] [Fintype κ] [DecidableEq κ]
  {ν : υ → Type*} [∀ i, Fintype (ν i)] [∀ i, DecidableEq (ν i)]
  {X : ∀ i, Matrix (ν i) π ℝ} {y : ∀ i, ν i → ℝ} {z : υ → κ → ℝ} {S : Matrix π π ℝ} {s : ℝ}

/-- `f`, the degrees of freedom of the squares about the own best paths. -/
def freeOf (π : Type*) [Fintype π] (ν : υ → Type*) [∀ i, Fintype (ν i)] : ℝ := ∑ i, ((Fintype.card (ν i) : ℝ) - Fintype.card π)

/-- The squares part is at least `R / s`. -/
lemma squares_ge (hX : ∀ i, Function.Injective (X i).mulVec) (hS : S.PosSemidef) (hs : 0 < s) (hI : 0 < (info X z S s).det) :
    ownSquares X y / s ≤ (∑ i, y i ⬝ᵥ ((covOf (X i) S s)⁻¹ *ᵥ y i)) - score X y z S s ⬝ᵥ ((info X z S s)⁻¹ *ᵥ score X y z S s) := by
  set γ := (info X z S s)⁻¹ *ᵥ score X y z S s with hγ
  have hIγ : info X z S s *ᵥ γ = score X y z S s := by
    rw [hγ, mulVec_mulVec, mul_nonsing_inv _ hI.ne'.isUnit, one_mulVec]
  have hsymm : ∀ i, ((covOf (X i) S s)⁻¹)ᵀ = (covOf (X i) S s)⁻¹ := fun i => by
    have := (cov_posDef (X i) hS hs).inv.1; simpa [IsHermitian] using this
  let A : ∀ i, Matrix (ν i) (κ × π) ℝ := fun i => X i * meanOfUnit π (z i)
  have each : ∀ i, (y i - A i *ᵥ γ) ⬝ᵥ ((covOf (X i) S s)⁻¹ *ᵥ (y i - A i *ᵥ γ))
      = y i ⬝ᵥ ((covOf (X i) S s)⁻¹ *ᵥ y i) - 2 * (γ ⬝ᵥ ((A i)ᵀ *ᵥ ((covOf (X i) S s)⁻¹ *ᵥ y i)))
        + γ ⬝ᵥ (((A i)ᵀ * (covOf (X i) S s)⁻¹ * A i) *ᵥ γ) := by
    intro i
    have h1 : (A i *ᵥ γ) ⬝ᵥ ((covOf (X i) S s)⁻¹ *ᵥ y i) = γ ⬝ᵥ ((A i)ᵀ *ᵥ ((covOf (X i) S s)⁻¹ *ᵥ y i)) := by
      rw [dotProduct_mulVec γ, vecMul_transpose]
    have h2 : y i ⬝ᵥ ((covOf (X i) S s)⁻¹ *ᵥ (A i *ᵥ γ)) = γ ⬝ᵥ ((A i)ᵀ *ᵥ ((covOf (X i) S s)⁻¹ *ᵥ y i)) := by
      rw [dotProduct_mulVec, ← mulVec_transpose, hsymm, dotProduct_comm, h1]
    have h3 : (A i *ᵥ γ) ⬝ᵥ ((covOf (X i) S s)⁻¹ *ᵥ (A i *ᵥ γ)) = γ ⬝ᵥ (((A i)ᵀ * (covOf (X i) S s)⁻¹ * A i) *ᵥ γ) := by
      have h4 : ∀ v, ((A i)ᵀ * (covOf (X i) S s)⁻¹ * A i) *ᵥ v = (A i)ᵀ *ᵥ ((covOf (X i) S s)⁻¹ *ᵥ (A i *ᵥ v)) := fun v => by
        simp only [mulVec_mulVec, Matrix.mul_assoc]
      rw [h4, dotProduct_mulVec γ, vecMul_transpose]
    rw [mulVec_sub, sub_dotProduct, dotProduct_sub, dotProduct_sub, h1, h2, h3]; ring
  have total : ∑ i, (y i - A i *ᵥ γ) ⬝ᵥ ((covOf (X i) S s)⁻¹ *ᵥ (y i - A i *ᵥ γ))
      = (∑ i, y i ⬝ᵥ ((covOf (X i) S s)⁻¹ *ᵥ y i)) - score X y z S s ⬝ᵥ γ := by
    rw [Finset.sum_congr rfl fun i _ => each i, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
      ← dotProduct_sum, ← dotProduct_sum]
    have e1 : ∑ i, (A i)ᵀ *ᵥ ((covOf (X i) S s)⁻¹ *ᵥ y i) = score X y z S s := rfl
    have e2 : ∑ i, ((A i)ᵀ * (covOf (X i) S s)⁻¹ * A i) *ᵥ γ = info X z S s *ᵥ γ := by unfold info; rw [sum_mulVec]
    rw [e1, e2, hIγ, dotProduct_comm γ]; ring
  rw [← total]
  unfold ownSquares
  rw [Finset.sum_div]
  refine Finset.sum_le_sum fun i _ => ?_
  have h := quad_unit (hX i) hS hs (y i) (meanOfUnit π (z i) *ᵥ γ)
  rwa [mulVec_mulVec] at h

/-- The cost from below, in the noise variance and the trace of the covariance. -/
lemma cost_ge (hX : ∀ i, Function.Injective (X i).mulVec) (hz : ∀ c : κ → ℝ, (∀ i, z i ⬝ᵥ c = 0) → c = 0)
    (hN : Fintype.card κ < Fintype.card υ) : ∃ η : ℝ, 0 < η ∧ ∃ c₀ : ℝ, ∀ p ∈ Covariances π,
      (freeOf π ν + ((Fintype.card υ : ℝ) - Fintype.card κ) * Fintype.card π) * Real.log p.1 + ownSquares X y / p.1
        + ((Fintype.card υ : ℝ) - Fintype.card κ) * Real.log (1 + p.2.trace / (p.1 * η)) + c₀ ≤ remlCost X y z p := by
  obtain ⟨η, hη, c₀, h⟩ := dets_ge hX hz
  have hd : (0 : ℝ) < (Fintype.card υ : ℝ) - Fintype.card κ := by
    have : (Fintype.card κ : ℝ) < Fintype.card υ := by exact_mod_cast hN
    linarith
  refine ⟨η, hη, c₀ + (∑ i, Real.log ((X i)ᵀ * X i).det)
    + ((Fintype.card υ : ℝ) - Fintype.card κ) * (Fintype.card π * Real.log η), ?_⟩
  rintro ⟨s, S⟩ ⟨hs, hS⟩
  have hs : 0 < s := hs
  have hS : S.PosSemidef := hS
  obtain ⟨hI, hdets⟩ := h s S hs hS
  have h1 := squares_ge (y := y) hX hS hs hI
  have h2 : ∀ i, Real.log (covOf (X i) S s).det = ((Fintype.card (ν i) : ℝ) - Fintype.card π) * Real.log s
      + (Real.log (pathCov (X i) S s).det + Real.log ((X i)ᵀ * X i).det) := by
    intro i
    have h3 := congrArg Real.log (det_unit (X := X i) (S := S) (hX i) hs)
    have p1 := (cov_posDef (X i) hS hs).det_pos
    have p2 := (pathCov_posDef (hX i) hS hs).det_pos
    have p3 := (gram_posDef (hX i)).det_pos
    rw [Real.log_mul p1.ne' (by positivity), Real.log_mul (by positivity) (mul_pos p2 p3).ne', Real.log_mul p2.ne' p3.ne',
      Real.log_pow, Real.log_pow] at h3
    linarith
  have h3 : Fintype.card π * Real.log (s * η) + Real.log (1 + S.trace / (s * η))
      ≤ Real.log (S + (s * η) • (1 : Matrix π π ℝ)).det := by
    have hsη := mul_pos hs hη
    have htr : 0 ≤ S.trace / (s * η) := div_nonneg hS.trace_nonneg hsη.le
    rw [← Real.log_pow, ← Real.log_mul (by positivity) (by positivity)]
    exact Real.log_le_log (by positivity) (shifted_det_ge hS hsη)
  rw [Real.log_mul hs.ne' hη.ne'] at h3
  have h4 := mul_le_mul_of_nonneg_left h3 hd.le
  have h5 : ∑ i, Real.log (covOf (X i) S s).det = freeOf π ν * Real.log s
      + ((∑ i, Real.log (pathCov (X i) S s).det) + ∑ i, Real.log ((X i)ᵀ * X i).det) := by
    rw [Finset.sum_congr rfl fun i _ => h2 i, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.sum_mul]; rfl
  unfold remlCost
  simp only
  rw [h5]
  nlinarith

omit [DecidableEq π] in
lemma entry_le (hS : S.PosSemidef) (a b : π) : |S a b| ≤ S.trace := by
  classical
  have hdiag : ∀ a, 0 ≤ S a a := fun a => hS.diag_nonneg
  have hsymm : S b a = S a b := by have := congrFun (congrFun hS.1 a) b; simpa using this
  have hle : ∀ a, S a a ≤ S.trace := fun a => Finset.single_le_sum (f := fun a => S a a) (fun a _ => hdiag a) (Finset.mem_univ a)
  have q : ∀ r : ℝ, 0 ≤ S a a + 2 * r * S a b + r ^ 2 * S b b := by
    intro r
    have h := hS.dotProduct_mulVec_nonneg (Pi.single a 1 + r • Pi.single b 1)
    have e : star (Pi.single a (1 : ℝ) + r • Pi.single b 1) ⬝ᵥ (S *ᵥ (Pi.single a 1 + r • Pi.single b 1))
        = S a a + r * S a b + (r * S b a + r * r * S b b) := by
      rw [star_trivial, mulVec_add, mulVec_smul, add_dotProduct, dotProduct_add, dotProduct_add, smul_dotProduct, smul_dotProduct,
        dotProduct_smul, dotProduct_smul]
      simp only [mulVec_single_one, single_one_dotProduct, col_apply, smul_eq_mul]
      ring
    rw [e, hsymm] at h
    linarith
  rw [abs_le]
  have h1 := q 1
  have h2 := q (-1)
  have := hle a
  have := hle b
  constructor <;> linarith

lemma inv_continuous {T : Type*} [TopologicalSpace T] {n : Type*} [Fintype n] [DecidableEq n] {f : T → Matrix n n ℝ}
    (hf : Continuous f) (h : ∀ x, (f x).det ≠ 0) : Continuous fun x => (f x)⁻¹ := by
  have : (fun x => (f x)⁻¹) = fun x => (f x).det⁻¹ • (f x).adjugate := funext fun x => by
    rw [inv_def, Ring.inverse_eq_inv]
  rw [this]
  exact (hf.matrix_det.inv₀ h).smul hf.matrix_adjugate

/-- The cost is continuous. -/
lemma cost_continuous (hX : ∀ i, Function.Injective (X i).mulVec) (hz : ∀ c : κ → ℝ, (∀ i, z i ⬝ᵥ c = 0) → c = 0) :
    ContinuousOn (remlCost X y z) (Covariances π) := by
  rw [continuousOn_iff_continuous_domRestrict]
  obtain ⟨η, hη, c₀, h⟩ := dets_ge hX hz
  have hV : ∀ i, Continuous fun p : Covariances π => covOf (X i) p.1.2 p.1.1 := fun i => by
    unfold covOf
    exact ((continuous_const.matrix_mul (continuous_subtypeVal.snd)).matrix_mul continuous_const).add
      ((continuous_subtypeVal.fst).smul continuous_const)
  have hVd : ∀ i (p : Covariances π), (covOf (X i) p.1.2 p.1.1).det ≠ 0 := fun i p => (cov_posDef (X i) p.2.2 p.2.1).det_pos.ne'
  have hVi := fun i => inv_continuous (hV i) (hVd i)
  have hI : Continuous fun p : Covariances π => info X z p.1.2 p.1.1 := by
    unfold info
    exact continuous_finsetSum _ fun i _ => (continuous_const.matrix_mul (hVi i)).matrix_mul continuous_const
  have hId : ∀ p : Covariances π, (info X z p.1.2 p.1.1).det ≠ 0 := fun p => (h p.1.1 p.1.2 p.2.1 p.2.2).1.ne'
  have hsc : Continuous fun p : Covariances π => score X y z p.1.2 p.1.1 := by
    unfold score
    exact continuous_finsetSum _ fun i _ => continuous_const.matrix_mulVec ((hVi i).matrix_mulVec continuous_const)
  unfold remlCost
  exact ((continuous_finsetSum _ fun i _ => (hV i).matrix_det.log (hVd i)).add (hI.matrix_det.log hId)).add
    ((continuous_finsetSum _ fun i _ => continuous_const.dotProduct ((hVi i).matrix_mulVec continuous_const)).sub
      (hsc.dotProduct ((inv_continuous hI hId).matrix_mulVec hsc)))

/-- **Theorem 17** of degradation_joint.rst. If there are more units than fixed effects of each parameter (`N > r`) and `R > 0`, the restricted
likelihood has a highest point over `s > 0` and all covariances, singular ones included. -/
theorem reml_best (hX : ∀ i, Function.Injective (X i).mulVec) (hz : ∀ c : κ → ℝ, (∀ i, z i ⬝ᵥ c = 0) → c = 0)
    (hN : Fintype.card κ < Fintype.card υ) (hR : 0 < ownSquares X y) :
    ∃ s S, 0 < s ∧ S.PosSemidef ∧ ∀ s' S', 0 < s' → S'.PosSemidef → remlCost X y z (s, S) ≤ remlCost X y z (s', S') := by
  obtain ⟨η, hη, c₀, hge⟩ := cost_ge (y := y) hX hz hN
  set d := (Fintype.card υ : ℝ) - Fintype.card κ with hd
  have hd0 : 0 < d := by
    have : (Fintype.card κ : ℝ) < Fintype.card υ := by exact_mod_cast hN
    simp only [hd]; linarith
  set φ := freeOf π ν + d * Fintype.card π with hφ
  -- there are degrees of freedom
  have hcard : ∀ i, (Fintype.card π : ℝ) ≤ Fintype.card (ν i) := fun i => by
    have := LinearMap.finrank_le_finrank_of_injective (f := (X i).mulVecLin) (hX i)
    simp only [Module.finrank_fintype_fun_eq_card] at this
    exact_mod_cast this
  have hf0 : 0 ≤ freeOf π ν := Finset.sum_nonneg fun i _ => sub_nonneg.2 (hcard i)
  have hφ0 : 0 < φ := by
    rcases isEmpty_or_nonempty π with hπ | hπ
    · by_contra hcon
      have h0 : freeOf π ν = 0 := by
        have h1 : (Fintype.card π : ℝ) = 0 := by simp
        rw [hφ, h1, mul_zero, add_zero] at hcon
        exact le_antisymm (not_lt.1 hcon) hf0
      have h1 : ∀ i, Fintype.card (ν i) = 0 := fun i => by
        have := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => sub_nonneg.2 (hcard i)).1 h0 i (Finset.mem_univ i)
        have h2 : (Fintype.card π : ℝ) = 0 := by simp
        rw [h2, sub_zero] at this; exact_mod_cast this
      have h2 : ownSquares X y = 0 := Finset.sum_eq_zero fun i _ => by
        have : IsEmpty (ν i) := Fintype.card_eq_zero_iff.1 (h1 i)
        simp [dotProduct]
      exact hR.ne' h2
    · have : (0 : ℝ) < Fintype.card π := by exact_mod_cast Fintype.card_pos
      positivity
  let p₀ : ℝ × Matrix π π ℝ := (1, 0)
  have hp₀ : p₀ ∈ Covariances π := ⟨one_pos, PosSemidef.zero⟩
  let R := ownSquares X y
  let M := remlCost X y z p₀ - c₀
  -- what is as good as `p₀` has a noise variance and a trace between two numbers
  let k := R / (2 * φ)
  have hk : 0 < k := div_pos hR (by linarith)
  let Q := max 1 (M - φ - φ * Real.log k)
  have hQ : 0 < Q := lt_of_lt_of_le one_pos (le_max_left _ _)
  let a := R / (2 * Q)
  have ha : 0 < a := div_pos hR (by linarith)
  let b := Real.exp (M / φ)
  let c := b * η * Real.exp ((M - φ * Real.log a) / d)
  have bounds : ∀ p ∈ Covariances π, remlCost X y z p ≤ remlCost X y z p₀ → a ≤ p.1 ∧ p.1 ≤ b ∧ p.2.trace ≤ c := by
    rintro ⟨s, S⟩ hp hle
    have h1 := (hge _ hp).trans hle
    obtain ⟨hs, hS⟩ := hp
    have hs : 0 < s := hs
    have hS : S.PosSemidef := hS
    simp only at h1 ⊢
    have htr := hS.trace_nonneg
    have hu : 0 ≤ S.trace / (s * η) := div_nonneg htr (mul_pos hs hη).le
    have hl : 0 ≤ Real.log (1 + S.trace / (s * η)) := Real.log_nonneg (by linarith)
    have hRs : 0 < R / s := div_pos hR hs
    have h2 : φ * Real.log s + R / s + d * Real.log (1 + S.trace / (s * η)) ≤ M := by simp only [M]; linarith
    have hdl := mul_nonneg hd0.le hl
    have hb : s ≤ b := by
      show s ≤ Real.exp (M / φ)
      rw [← Real.log_le_iff_le_exp hs, le_div_iff₀ hφ0]; linarith
    have hsa : a ≤ s := by
      have h3 := Real.log_le_sub_one_of_pos (div_pos hk hs)
      rw [Real.log_div hk.ne' hs.ne'] at h3
      have h4 := mul_le_mul_of_nonneg_left h3 hφ0.le
      have h5 : φ * (k / s - 1) = R / s / 2 - φ := by simp only [k]; field_simp
      rw [h5] at h4
      have h6 : R / s / 2 ≤ Q := le_trans (by linarith) (le_max_right _ _)
      show R / (2 * Q) ≤ s
      rw [div_le_iff₀ (by linarith)]
      rw [div_div, div_le_iff₀ (by linarith)] at h6
      linarith
    refine ⟨hsa, hb, ?_⟩
    have h3 : d * Real.log (1 + S.trace / (s * η)) ≤ M - φ * Real.log a := by
      have := mul_le_mul_of_nonneg_left (Real.log_le_log ha hsa) hφ0.le
      linarith
    have h4 : 1 + S.trace / (s * η) ≤ Real.exp ((M - φ * Real.log a) / d) := by
      rw [← Real.log_le_iff_le_exp (by linarith), le_div_iff₀ hd0]; linarith
    have h5 : S.trace ≤ Real.exp ((M - φ * Real.log a) / d) * (s * η) := by
      rw [← div_le_iff₀ (mul_pos hs hη)]; linarith
    refine h5.trans ?_
    show _ ≤ b * η * Real.exp ((M - φ * Real.log a) / d)
    have : s * η ≤ b * η := mul_le_mul_of_nonneg_right hb hη.le
    have := mul_le_mul_of_nonneg_left this (Real.exp_pos ((M - φ * Real.log a) / d)).le
    linarith
  -- which is a compact set
  let K : Set (ℝ × Matrix π π ℝ) := (Icc a b ×ˢ {S : Matrix π π ℝ | ∀ i, S i ∈ {v : π → ℝ | ∀ j, v j ∈ Icc (-c) c}}) ∩ {p | p.2.PosSemidef}
  have hPSD : IsClosed {S : Matrix π π ℝ | S.PosSemidef} := by
    have : {S : Matrix π π ℝ | S.PosSemidef} = {S | Sᴴ = S} ∩ ⋂ x : π → ℝ, {S | 0 ≤ star x ⬝ᵥ (S *ᵥ x)} := by
      ext S
      simp only [mem_ofPred_eq, mem_inter_iff, mem_iInter]
      exact posSemidef_iff_dotProduct_mulVec
    rw [this]
    refine (isClosed_eq (by fun_prop) continuous_id).inter (isClosed_iInter fun x => isClosed_le continuous_const ?_)
    exact continuous_const.dotProduct (continuous_id.matrix_mulVec continuous_const)
  have hK : IsCompact K := by
    refine IsCompact.inter_right (isCompact_Icc.prod ?_) (hPSD.preimage continuous_snd)
    exact isCompact_pi_infinite fun _ => isCompact_pi_infinite fun _ => isCompact_Icc
  have hKJ : K ⊆ Covariances π := fun p hp => ⟨ha.trans_le hp.1.1.1, hp.2⟩
  obtain ⟨⟨s, S⟩, hsS, hbest⟩ := exists_highest_of_bounded (f := fun p => -remlCost X y z p) hK hKJ
    ((cost_continuous hX hz).neg.mono hKJ) hp₀ fun p hp hle => by
      obtain ⟨h1, h2, h3⟩ := bounds p hp (neg_le_neg_iff.1 hle)
      refine ⟨⟨⟨h1, h2⟩, fun i j => ?_⟩, hp.2⟩
      exact abs_le.1 ((entry_le hp.2 i j).trans h3)
  exact ⟨s, S, hsS.1, hsS.2, fun s' S' h1 h2 => neg_le_neg_iff.1 (hbest (s', S') ⟨h1, h2⟩)⟩

end Surpyval.DegradationRemlExists

#print axioms Surpyval.DegradationRemlExists.reml_best
