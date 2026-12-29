import SurpyvalProofs.CopulasCensored

/-!
# The Gaussian of several series has a best answer

`docs/proofs/copulas.rst`, Theorem 6. In the place of the page's bound on the density of the series seen
(Fischer's inequality) stands a cruder one that holds for every row: `log P ≤ constant - (log det R) / 2`.
In the place of the least eigenvalue stands `tr R⁻¹`.
-/

open Set Matrix MeasureTheory Filter Topology

namespace Surpyval.CopulasSix

open CopulasMatrices CopulasCensored

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- A correlation matrix without a zero eigenvalue. -/
def Corr (R : Matrix ι ι ℝ) : Prop := R.PosDef ∧ ∀ i, R i i = 1

/-! ## Bounds on a correlation matrix -/

lemma form_le_trace {R : Matrix ι ι ℝ} (hR : R.PosDef) (z : ι → ℝ) :
    z ⬝ᵥ (R *ᵥ z) ≤ R.trace * (z ⬝ᵥ z) := by
  obtain ⟨U, d, hU, eR⟩ := turn_diag hR.1
  have hB : IsUnit U.det := (isUnit_iff_isUnit_det U).mp (IsUnit.of_mul_eq_one Uᵀ hU)
  have hd := (diag_pos hB d).mp (eR ▸ hR)
  have hU' : Uᵀ * U = 1 := mul_eq_one_comm.mp hU
  have tr : R.trace = ∑ i, d i := by
    rw [eR, trace_mul_comm, ← Matrix.mul_assoc, hU', Matrix.one_mul, trace_diagonal]
  have f1 : z ⬝ᵥ (R *ᵥ z) = ∑ i, d i * (Uᵀ *ᵥ z) i ^ 2 := by
    rw [eR, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose]
    simp only [dotProduct, mulVec_diagonal]
    exact Finset.sum_congr rfl fun i _ => by ring
  have f2 : z ⬝ᵥ z = ∑ i, (Uᵀ *ᵥ z) i ^ 2 := by
    calc z ⬝ᵥ z = z ⬝ᵥ ((U * Uᵀ) *ᵥ z) := by rw [hU, one_mulVec]
      _ = (Uᵀ *ᵥ z) ⬝ᵥ (Uᵀ *ᵥ z) := by rw [← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose]
      _ = _ := by simp only [dotProduct, sq]
  rw [f1, f2, tr, Finset.mul_sum]
  exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right
    (Finset.single_le_sum (fun j _ => (hd j).le) (Finset.mem_univ i)) (sq_nonneg _)

omit [DecidableEq ι] in
lemma corr_trace {R : Matrix ι ι ℝ} (hR : Corr R) : R.trace = Fintype.card ι := by
  simp [trace, hR.2]

/-- `zᵀ R⁻¹ z ≥ |z|² / D`: no eigenvalue of a correlation matrix is above `D`. -/
lemma corr_form [Nonempty ι] {R : Matrix ι ι ℝ} (hR : Corr R) (z : ι → ℝ) :
    1 / (Fintype.card ι : ℝ) * (z ⬝ᵥ z) ≤ form R z := by
  have D : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have h1 := le_form hR.1 z ((1 / (Fintype.card ι : ℝ)) • z)
  have h2 := form_le_trace hR.1 z
  rw [corr_trace hR] at h2
  simp only [smul_dotProduct, mulVec_smul, dotProduct_smul, smul_eq_mul] at h1
  have h3 := mul_le_mul_of_nonneg_left h2 (show 0 ≤ 1 / (Fintype.card ι : ℝ) * (1 / Fintype.card ι) by positivity)
  have e : 1 / (Fintype.card ι : ℝ) * (1 / Fintype.card ι) * (Fintype.card ι * (z ⬝ᵥ z))
      = 1 / (Fintype.card ι : ℝ) * (z ⬝ᵥ z) := by field_simp
  rw [e] at h3
  linarith

lemma corr_entry {R : Matrix ι ι ℝ} (hR : Corr R) (i j : ι) : R i j ∈ Icc (-1 : ℝ) 1 := by
  rcases eq_or_ne i j with rfl | hij
  · rw [hR.2]; exact ⟨by norm_num, le_rfl⟩
  have s : R j i = R i j := by
    have h : Rᵀ = R := by simpa [IsHermitian] using hR.1.1
    exact congrFun (congrFun h i) j
  have key : ∀ a : ℝ, 0 ≤ 1 + a ^ 2 + 2 * a * R i j := fun a => by
    have := hR.1.posSemidef.dotProduct_mulVec_nonneg (Pi.single i 1 + a • Pi.single j 1)
    simp only [star_trivial, mulVec_add, mulVec_smul, dotProduct_add, add_dotProduct, smul_dotProduct,
      dotProduct_smul, single_one_dotProduct, mulVec_single_one, col_apply, hR.2, s, smul_eq_mul] at this
    linarith
  have k1 := key 1
  have k2 := key (-1)
  constructor <;> linarith

/-- With `tr R⁻¹ ≤ τ` no eigenvalue of `R` is below `1 / τ`. -/
lemma above_of_trace {R : Matrix ι ι ℝ} (hR : R.PosDef) {τ : ℝ} (h0 : 0 < τ) (h : (R⁻¹).trace ≤ τ) :
    (R - τ⁻¹ • (1 : Matrix ι ι ℝ)).PosSemidef := by
  refine .of_dotProduct_mulVec_nonneg (hR.1.sub ?_) fun z => ?_
  · simp [IsHermitian]
  have h1 := le_form hR.inv z ((τ⁻¹) • z)
  have e : form R⁻¹ z = z ⬝ᵥ (R *ᵥ z) := by
    rw [form, nonsing_inv_nonsing_inv _ (hR.isUnit.map detMonoidHom)]
  have h2 := form_le_trace hR.inv z
  have z0 : 0 ≤ z ⬝ᵥ z := by
    simp only [dotProduct]; exact Finset.sum_nonneg fun i _ => mul_self_nonneg _
  rw [e] at h1
  simp only [smul_dotProduct, mulVec_smul, dotProduct_smul, smul_eq_mul] at h1
  have h3 : τ⁻¹ * (τ⁻¹ * (z ⬝ᵥ (R⁻¹ *ᵥ z))) ≤ τ⁻¹ * (z ⬝ᵥ z) := by
    have i0 : 0 < τ⁻¹ := inv_pos.mpr h0
    refine mul_le_mul_of_nonneg_left ?_ i0.le
    rw [inv_mul_le_iff₀ h0]
    exact h2.trans (mul_le_mul_of_nonneg_right h z0)
  simp only [star_trivial, sub_mulVec, dotProduct_sub, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul]
  linarith

/-! ## A row's integral -/

/-- An integral that does not depend on the matrix and is not below that of the row. -/
noncomputable def most (r : Row ι) : ℝ :=
  ∫ y : Fin r.n → ℝ, ∏ j, Real.exp (-(1 / (Fintype.card ι : ℝ) / 2) * y j ^ 2)

omit [DecidableEq ι] in
lemma most_integrable [Nonempty ι] (r : Row ι) :
    Integrable fun y : Fin r.n → ℝ => ∏ j, Real.exp (-(1 / (Fintype.card ι : ℝ) / 2) * y j ^ 2) := by
  have D : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  exact Integrable.fintype_prod (f := fun _ x => Real.exp (-(1 / (Fintype.card ι : ℝ) / 2) * x ^ 2))
    fun _ => integrable_exp_neg_mul_sq (by positivity)

lemma under_most [Nonempty ι] (r : Row ι) {R : Matrix ι ι ℝ} (hR : Corr R) (y : Fin r.n → ℝ) :
    Real.exp (-(form R (r.scores y) / 2)) ≤ ∏ j, Real.exp (-(1 / (Fintype.card ι : ℝ) / 2) * y j ^ 2) := by
  have D : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  exact whole_le r (by positivity) (corr_form hR) y

lemma mass_le [Nonempty ι] (r : Row ι) {R : Matrix ι ι ℝ} (hR : Corr R) : r.mass R ≤ most r := by
  refine (setIntegral_le_integral (whole_integrable r hR.1)
    (Eventually.of_forall fun y => (Real.exp_pos _).le)).trans ?_
  exact integral_mono (whole_integrable r hR.1) (most_integrable r) (under_most r hR)

lemma inv_cont : ContinuousOn (fun R : Matrix ι ι ℝ => R⁻¹) {R | R.det ≠ 0} := by
  have e : ∀ R : Matrix ι ι ℝ, R⁻¹ = (R.det)⁻¹ • R.adjugate := fun R => by
    rw [inv_def, Ring.inverse_eq_inv']
  simp only [e]
  have d : Continuous fun R : Matrix ι ι ℝ => R.det := continuous_id.matrix_det
  have a : Continuous fun R : Matrix ι ι ℝ => R.adjugate := continuous_id.matrix_adjugate
  exact (d.continuousOn.inv₀ fun R hR => hR).smul a.continuousOn

lemma form_cont (z : ι → ℝ) : ContinuousOn (fun R : Matrix ι ι ℝ => form R z) {R | R.PosDef} := by
  have h : Continuous fun M : Matrix ι ι ℝ => z ⬝ᵥ (M *ᵥ z) := by
    simp only [dotProduct, mulVec]
    fun_prop
  exact h.comp_continuousOn (inv_cont.mono fun R hR => (PosDef.det_pos hR).ne')

omit [Fintype ι] [DecidableEq ι] in
lemma exp_half {X : Type*} [TopologicalSpace X] {S : Set X} {f : X → ℝ} (h : ContinuousOn f S) :
    ContinuousOn (fun x => Real.exp (-(f x / 2))) S := by fun_prop

omit [Fintype ι] [DecidableEq ι] in
lemma three {X : Type*} [TopologicalSpace X] {S : Set X} {f g : X → ℝ} (hf : ContinuousOn f S)
    (hg : ContinuousOn g S) (c : ℝ) : ContinuousOn (fun x => f x - g x / 2 + c) S := by fun_prop

omit [Fintype ι] [DecidableEq ι] in
lemma two {X : Type*} [TopologicalSpace X] {S : Set X} {f g : X → ℝ} (hf : ContinuousOn f S)
    (hg : ContinuousOn g S) (a b : ℝ) : ContinuousOn (fun x => a * f x + b * g x) S := by fun_prop

lemma mass_cont [Nonempty ι] (r : Row ι) : ContinuousOn r.mass {R : Matrix ι ι ℝ | Corr R} := by
  have key : ∀ y : Fin r.n → ℝ,
      ContinuousOn (fun R : Matrix ι ι ℝ => Real.exp (-(form R (r.scores y) / 2))) {R | Corr R} := fun y =>
    exp_half ((form_cont (r.scores y)).mono fun R hR => hR.1)
  have : FirstCountableTopology (Matrix ι ι ℝ) :=
    inferInstanceAs (FirstCountableTopology (ι → ι → ℝ))
  have := continuousOn_of_dominated (μ := volume.restrict r.box) (s := {R : Matrix ι ι ℝ | Corr R})
    (F := fun R y => Real.exp (-(form R (r.scores y) / 2)))
    (bound := fun y => ∏ j, Real.exp (-(1 / (Fintype.card ι : ℝ) / 2) * y j ^ 2))
    (fun R _ => (whole_cont r R).aestronglyMeasurable) (fun R hR => Eventually.of_forall fun y => by
      rw [Real.norm_of_nonneg (Real.exp_pos _).le]; exact under_most r hR y)
    (most_integrable r).integrableOn (Eventually.of_forall key)
  exact this

/-! ## The log-likelihood -/

section

variable {I : Type*} [Fintype I] (rows : I → Row ι) (n : I → ℝ) (N : ℝ) (W : Matrix ι ι ℝ)

lemma logLik_cont [Nonempty ι] : ContinuousOn (logLik rows n N W) {R : Matrix ι ι ℝ | Corr R} := by
  have dc : ContinuousOn (fun R : Matrix ι ι ℝ => Real.log R.det) {R | Corr R} :=
    ContinuousOn.log (continuous_id.matrix_det).continuousOn fun R hR => hR.1.det_pos.ne'
  have tc : ContinuousOn (fun R : Matrix ι ι ℝ => (R⁻¹ * W).trace) {R | Corr R} := by
    have : Continuous fun M : Matrix ι ι ℝ => (M * W).trace :=
      (continuous_id.matrix_mul continuous_const).matrix_trace
    exact this.comp_continuousOn (inv_cont.mono fun R hR => hR.1.det_pos.ne')
  have f1 : ContinuousOn (fun R => fit 1 1 W R) {R | Corr R} := two dc tc 1 1
  have g1 : ∀ i, ContinuousOn (fun R => Real.log ((rows i).like R)) {R | Corr R} := fun i => by
    have m : ContinuousOn (fun R => Real.log ((rows i).mass R)) {R | Corr R} :=
      (mass_cont (rows i)).log fun R hR => (mass_pos (rows i) hR.1).ne'
    exact (three m dc (rows i).rest).congr fun R hR => log_like (rows i) hR.1
  have g2 : ContinuousOn (fun R => ∑ i, n i * Real.log ((rows i).like R)) {R | Corr R} :=
    continuousOn_finsetSum _ fun i _ => continuousOn_const.mul (g1 i)
  have := two f1 g2 (-(N / 2)) 1
  simp only [one_mul] at this
  exact this

/-- The log-likelihood is at most a constant less a multiple of `tr R⁻¹`. -/
lemma logLik_le [Nonempty ι] (hN : 0 < N) (hn : ∀ i, 0 ≤ n i) (hW : W.PosDef) :
    ∃ c k, 0 < k ∧ ∀ R, Corr R → logLik rows n N W R ≤ c - k * (R⁻¹).trace := by
  classical
  -- `W ≥ ω`
  obtain ⟨ω, ω0, hω⟩ : ∃ ω : ℝ, 0 < ω ∧ (W - ω • (1 : Matrix ι ι ℝ)).PosSemidef := by
    have t0 : 0 < (W⁻¹).trace := hW.inv.trace_pos
    exact ⟨(W⁻¹).trace⁻¹, inv_pos.mpr t0, above_of_trace hW t0 le_rfl⟩
  set C := ∑ i, n i with hC
  have C0 : 0 ≤ C := Finset.sum_nonneg fun i _ => hn i
  set δ := N * ω / (2 * (N + C)) with hδ
  have δ0 : 0 < δ := by positivity
  let D : ℝ := (Fintype.card ι : ℝ)
  refine ⟨∑ i, n i * (Real.log (most (rows i)) + (rows i).rest) + (N + C) / 2 * (D * (-1 - Real.log δ)),
    N * ω / 4, by positivity, fun R hR => ?_⟩
  -- the determinant
  have ld : -Real.log R.det ≤ δ * (R⁻¹).trace + D * (-1 - Real.log δ) := by
    obtain ⟨U, d, hU, e⟩ := turn_diag hR.1.inv.1
    have hB : IsUnit U.det := (isUnit_iff_isUnit_det U).mp (IsUnit.of_mul_eq_one Uᵀ hU)
    have hd := (diag_pos hB d).mp (e ▸ hR.1.inv)
    have hU' : Uᵀ * U = 1 := mul_eq_one_comm.mp hU
    have tr : (R⁻¹).trace = ∑ i, d i := by
      rw [e, trace_mul_comm, ← Matrix.mul_assoc, hU', Matrix.one_mul, trace_diagonal]
    have dt : (R⁻¹).det = ∏ i, d i := by
      rw [e, diag_det]
      have : U.det ^ 2 = 1 := by
        have := congrArg det hU
        rw [det_mul, det_transpose, det_one] at this; rw [sq]; exact this
      rw [this, one_mul]
    have l1 : -Real.log R.det = ∑ i, Real.log (d i) := by
      rw [← Real.log_prod fun i _ => (hd i).ne', ← dt, det_nonsing_inv, Ring.inverse_eq_inv', Real.log_inv]
    have l2 : ∑ i, Real.log (d i) ≤ ∑ i : ι, (δ * d i + (-1 - Real.log δ)) := by
      refine Finset.sum_le_sum fun i _ => ?_
      have := Real.log_le_sub_one_of_pos (mul_pos δ0 (hd i))
      rw [Real.log_mul δ0.ne' (hd i).ne'] at this; linarith
    rw [l1, tr]
    refine l2.trans (le_of_eq ?_)
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, nsmul_eq_mul, Finset.card_univ]
  -- the trace with `W`
  have tw : ω * (R⁻¹).trace ≤ (R⁻¹ * W).trace := by
    obtain ⟨B, d, hB, e1, e2⟩ := together hR.1.inv hω.1
    have h : 0 ≤ (R⁻¹ * (W - ω • (1 : Matrix ι ι ℝ))).trace := by
      have p : (Bᵀ * (W - ω • (1 : Matrix ι ι ℝ)) * B).PosSemidef := by
        simpa using hω.conjTranspose_mul_mul_same B
      have := p.trace_nonneg
      rwa [Matrix.mul_assoc, trace_mul_comm, Matrix.mul_assoc, ← e1, trace_mul_comm] at this
    rw [Matrix.mul_sub, trace_sub, Matrix.mul_smul, Matrix.mul_one, trace_smul, smul_eq_mul] at h
    linarith
  -- the other rows
  have ot : ∑ i, n i * Real.log ((rows i).like R)
      ≤ ∑ i, n i * (Real.log (most (rows i)) + (rows i).rest) + C / 2 * -Real.log R.det := by
    have : ∑ i, n i * Real.log ((rows i).like R)
        ≤ ∑ i, (n i * (Real.log (most (rows i)) + (rows i).rest) + n i * (-Real.log R.det / 2)) := by
      refine Finset.sum_le_sum fun i _ => ?_
      rw [← mul_add]
      refine mul_le_mul_of_nonneg_left ?_ (hn i)
      rw [log_like (rows i) hR.1]
      linarith [Real.log_le_log (mass_pos (rows i) hR.1) (mass_le (rows i) hR)]
    refine this.trans (le_of_eq ?_)
    rw [Finset.sum_add_distrib, ← Finset.sum_mul]; ring
  simp only [logLik, fit, one_mul]
  have h1 := mul_le_mul_of_nonneg_left ld (show 0 ≤ (N + C) / 2 by positivity)
  have h2 := mul_le_mul_of_nonneg_left tw (show 0 ≤ N / 2 by positivity)
  have h3 : (N + C) / 2 * (δ * (R⁻¹).trace) = N * ω / 4 * (R⁻¹).trace := by
    rw [hδ]; field_simp; ring
  rw [mul_add, h3] at h1
  linarith

/-- **Theorem 6** of copulas.rst. If `N > 0` and `W` is not singular, there is a best answer, whatever the
other rows say: over all correlation matrices, or over those of any closed set `K` (with all correlations
equal, for one) that has a correlation matrix. -/
theorem six [Nonempty ι] (hN : 0 < N) (hn : ∀ i, 0 ≤ n i) (hW : W.PosDef) {K : Set (Matrix ι ι ℝ)}
    (hK : IsClosed K) (some : ∃ R ∈ K, Corr R) :
    ∃ R ∈ K, Corr R ∧ ∀ S ∈ K, Corr S → logLik rows n N W S ≤ logLik rows n N W R := by
  obtain ⟨R₀, k0, h0⟩ := some
  obtain ⟨c, k, kp, le⟩ := logLik_le rows n N W hN hn hW
  set τ := max 1 ((c - logLik rows n N W R₀) / k) with hτ
  have τ0 : 0 < τ := one_pos.trans_le (le_max_left _ _)
  have near : ∀ R, Corr R → logLik rows n N W R₀ ≤ logLik rows n N W R →
      (R - τ⁻¹ • (1 : Matrix ι ι ℝ)).PosSemidef := fun R hR h => by
    refine above_of_trace hR.1 τ0 (le_max_of_le_right ?_)
    rw [le_div_iff₀ kp]
    linarith [le R hR]
  let A : Set (Matrix ι ι ℝ) :=
    {R | R ∈ K ∧ (R - τ⁻¹ • (1 : Matrix ι ι ℝ)).PosSemidef ∧ ∀ i, R i i = 1}
  have AC : ∀ R ∈ A, Corr R := fun R hR => by
    refine ⟨?_, hR.2.2⟩
    have := (PosDef.one (n := ι) (R := ℝ)).smul (inv_pos.mpr τ0)
    have := this.add_posSemidef hR.2.1
    simpa using this
  have clA : IsClosed A := by
    have psd : IsClosed {R : Matrix ι ι ℝ | (R - τ⁻¹ • (1 : Matrix ι ι ℝ)).PosSemidef} := by
      have e : {R : Matrix ι ι ℝ | (R - τ⁻¹ • (1 : Matrix ι ι ℝ)).PosSemidef}
          = {R | Rᵀ = R} ∩ ⋂ x : ι → ℝ, {R | 0 ≤ x ⬝ᵥ ((R - τ⁻¹ • (1 : Matrix ι ι ℝ)) *ᵥ x)} := by
        ext R
        simp only [mem_ofPred_eq, mem_inter_iff, mem_iInter]
        have h1 : (R - τ⁻¹ • (1 : Matrix ι ι ℝ)).IsHermitian ↔ Rᵀ = R := by
          simp [IsHermitian]
        constructor
        · intro h; exact ⟨h1.mp h.1, fun x => by simpa using h.dotProduct_mulVec_nonneg x⟩
        · intro h; exact .of_dotProduct_mulVec_nonneg (h1.mpr h.1) fun x => by simpa using h.2 x
      rw [e]
      refine (isClosed_eq (continuous_id.matrix_transpose) continuous_id).inter
        (isClosed_iInter fun x => isClosed_le continuous_const ?_)
      simp only [dotProduct, mulVec, sub_apply]
      fun_prop
    have dg : IsClosed {R : Matrix ι ι ℝ | ∀ i, R i i = 1} := by
      simp only [ofPred_forall]
      exact isClosed_iInter fun i => isClosed_eq (by fun_prop) continuous_const
    exact hK.inter (psd.inter dg)
  have cA : IsCompact A := by
    have b : IsCompact (univ.pi fun _ : ι => univ.pi fun _ : ι => Icc (-1 : ℝ) 1) :=
      isCompact_univ_pi fun _ => isCompact_univ_pi fun _ => isCompact_Icc
    exact b.of_isClosed_subset clA fun R hR i _ j _ => corr_entry (AC R hR) i j
  have A0 : R₀ ∈ A := ⟨k0, near R₀ h0 le_rfl, h0.2⟩
  obtain ⟨R, hR, best⟩ := cA.exists_isMaxOn ⟨R₀, A0⟩ ((logLik_cont rows n N W).mono AC)
  refine ⟨R, hR.1, AC R hR, fun S hS cS => ?_⟩
  rcases le_total (logLik rows n N W S) (logLik rows n N W R₀) with h | h
  · exact h.trans (best A0)
  · exact best ⟨hS, near S cS h, cS.2⟩

end

end Surpyval.CopulasSix

#print axioms Surpyval.CopulasSix.six
