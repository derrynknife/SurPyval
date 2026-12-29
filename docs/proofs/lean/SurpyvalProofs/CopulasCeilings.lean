import SurpyvalProofs.CopulasMarginal

/-!
# How the hypothesis of Theorem 8 is shown

`docs/proofs/copulas.rst`, after Theorem 8, steps 1 to 3: ceilings on the rows that are not seen in
every series, and what they leave for the eigenvalues `m` of `R⁻¹ W`.
-/

open Set Matrix MeasureTheory

namespace Surpyval.CopulasCeilings

open CopulasMatrices CopulasCensored CopulasSix CopulasMarginal

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-! ## Two matrices, one above the other -/

lemma log_det_le_trace {M : Matrix ι ι ℝ} (hM : M.PosDef) :
    Real.log M.det ≤ M.trace - Fintype.card ι := by
  have h := gap_frame (B := (1 : Matrix ι ι ℝ)) (by simp) (m := fun _ => 1) fun _ => one_pos
  have g := fit_gap (W := M) (R := 1) hM PosDef.one
  obtain ⟨B, m, hB, e1, e2⟩ := together (PosDef.one (n := ι) (R := ℝ)) hM.1
  have hm := (diag_pos hB m).mp (e2 ▸ hM)
  have k := gap_frame hB hm
  rw [← e1, ← e2] at k
  have p : 0 ≤ gap M (1 : Matrix ι ι ℝ) := by
    rw [k]; exact Finset.sum_nonneg fun i _ => gap_nonneg (hm i)
  simp only [gap, inv_one, Matrix.one_mul] at p
  linarith

lemma form_anti {M L : Matrix ι ι ℝ} (hM : M.PosDef) (hL : L.PosDef) (h : (L - M).PosSemidef) (z : ι → ℝ) :
    form L z ≤ form M z := by
  rw [form_eq hL]
  have h1 := le_form hM z (L⁻¹ *ᵥ z)
  have h2 := h.dotProduct_mulVec_nonneg (L⁻¹ *ᵥ z)
  simp only [star_trivial, sub_mulVec, dotProduct_sub] at h2
  linarith

lemma det_mono {M L : Matrix ι ι ℝ} (hM : M.PosDef) (hL : L.PosDef) (h : (L - M).PosSemidef) :
    M.det ≤ L.det := by
  -- `log det (M L⁻¹) ≤ tr (M L⁻¹) - D ≤ 0`
  obtain ⟨B, d, hB, e1, e2⟩ := together hL hM.1
  have hd := (diag_pos hB d).mp (e2 ▸ hM)
  have le : ∀ i, d i ≤ 1 := fun i => by
    have e : L - M = B * Matrix.diagonal (fun i => 1 - d i) * Bᵀ := by
      have : Matrix.diagonal (fun i => 1 - d i) = (1 : Matrix ι ι ℝ) - Matrix.diagonal d := by
        ext i j; by_cases k : i = j <;> simp [k]
      rw [this, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, ← e1, ← e2]
    have s := share_diag hB (fun i => 1 - d i) i
    rw [← e] at s
    have := (h.conjTranspose_mul_mul_same (B⁻¹)ᵀ).diag_nonneg (i := i)
    have : 0 ≤ share B (L - M) i := by simpa [share] using this
    linarith
  have e1' : L = B * Matrix.diagonal (fun _ => (1 : ℝ)) * Bᵀ := by simpa using e1
  rw [e1', e2, diag_det, diag_det]
  refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg _)
  exact Finset.prod_le_prod₀ (fun i _ => (hd i).le) fun i _ => le i

/-! ## The block of the series seen -/

/-- The matrix with the series seen first. -/
def order (r : Row ι) (R : Matrix ι ι ℝ) : Matrix (Fin r.k ⊕ Fin r.n) (Fin r.k ⊕ Fin r.n) ℝ :=
  R.submatrix r.who.symm r.who.symm

/-- The block of the series seen: `R_S` of the page. -/
def own (r : Row ι) (R : Matrix ι ι ℝ) : Matrix (Fin r.k) (Fin r.k) ℝ := (order r R).toBlocks₁₁

omit [Fintype ι] [DecidableEq ι] in
lemma order_pos (r : Row ι) {R : Matrix ι ι ℝ} (hR : R.PosDef) : (order r R).PosDef :=
  hR.submatrix r.who.symm.injective

omit [Fintype ι] [DecidableEq ι] in
lemma own_pos (r : Row ι) {R : Matrix ι ι ℝ} (hR : R.PosDef) : (own r R).PosDef :=
  (order_pos r hR).submatrix Sum.inl_injective

lemma form_order (r : Row ι) (R : Matrix ι ι ℝ) (y : Fin r.n → ℝ) :
    form R (r.scores y) = form (order r R) (Sum.elim r.seen y) := by
  have e : r.scores y = Sum.elim r.seen y ∘ r.who := rfl
  rw [form, form, order, inv_submatrix_equiv, submatrix_mulVec_equiv, e, Equiv.symm_symm]
  rw [← dotProduct_comp_equiv_symm]

lemma det_order (r : Row ι) (R : Matrix ι ι ℝ) : (order r R).det = R.det := det_submatrix_equiv_self _ _

omit [DecidableEq ι] in
lemma card_row (r : Row ι) : (Fintype.card ι : ℝ) = r.k + r.n := by
  have := Fintype.card_congr r.who
  rw [Fintype.card_sum, Fintype.card_fin, Fintype.card_fin] at this
  exact_mod_cast this

/-- **A row is at most as likely as what is seen of it**: the density of the series seen. -/
theorem like_le_seen (r : Row ι) {R : Matrix ι ι ℝ} (hR : R.PosDef) : Real.log (r.like R)
    ≤ -(Real.log (own r R).det / 2) - form (own r R) r.seen / 2 + (∑ i, r.seen i ^ 2) / 2 := by
  have hX := order_pos r hR
  have dX := hX.det_pos
  have dA := (own_pos r hR).det_pos
  have m : r.mass R ≤ √(2 * Real.pi) ^ r.n * (√R.det / √(own r R).det)
      * Real.exp (-(form (own r R) r.seen / 2)) := by
    refine (setIntegral_le_integral (whole_integrable r hR)
      (Filter.Eventually.of_forall fun y => (Real.exp_pos _).le)).trans (le_of_eq ?_)
    simp only [form_order]
    rw [marginal hX, det_order, Fintype.card_fin]; rfl
  have p : 0 < 2 * Real.pi := by positivity
  have dR := hR.det_pos
  have l := Real.log_le_log (mass_pos r hR) m
  rw [Real.log_mul (by positivity) (Real.exp_ne_zero _), Real.log_mul (by positivity) (by positivity),
    Real.log_exp, Real.log_pow, Real.log_div (by positivity) (by positivity), Real.log_sqrt p.le,
    Real.log_sqrt dR.le, Real.log_sqrt dA.le] at l
  rw [log_like r hR, Row.rest, card_row r, Finset.sum_sub_distrib]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← Finset.sum_div]
  linarith

/-! ## Step 1 -/

omit [Fintype ι] [DecidableEq ι] in
lemma own_corr (r : Row ι) {R : Matrix ι ι ℝ} (hR : Corr R) : Corr (own r R) :=
  ⟨own_pos r hR.1, fun _ => hR.2 _⟩

/-- `det R ≤ det R_S` for a correlation matrix (Fischer). -/
lemma det_le_own (r : Row ι) {R : Matrix ι ι ℝ} (hR : Corr R) : R.det ≤ (own r R).det := by
  have hX := order_pos r hR.1
  obtain ⟨-, pT, -, -, dt⟩ := blocks hX
  set T := (order r R)⁻¹.toBlocks₂₂
  -- the diagonal of `T⁻¹` is at most that of `R`
  have dg : ∀ i, T⁻¹ i i ≤ 1 := fun i => by
    have h0 := form_eq pT (Pi.single i 1)
    have h1 := le_form hX.inv (Sum.elim 0 (Pi.single i 1)) (Sum.elim 0 (T⁻¹ *ᵥ Pi.single i 1))
    have h2 : form (order r R)⁻¹ (Sum.elim 0 (Pi.single i 1)) = 1 := by
      rw [form, nonsing_inv_nonsing_inv _ (hX.isUnit.map detMonoidHom)]
      have e : (Sum.elim 0 (Pi.single i 1) : Fin r.k ⊕ Fin r.n → ℝ) = Pi.single (Sum.inr i) 1 := by
        funext x; cases x with
        | inl a => simp
        | inr a => by_cases h : a = i <;> simp [h, Pi.single_apply]
      rw [e, single_one_dotProduct, mulVec_single_one]
      exact hR.2 _
    have h3 : (Sum.elim 0 (T⁻¹ *ᵥ Pi.single i 1) : Fin r.k ⊕ Fin r.n → ℝ) ⬝ᵥ
        ((order r R)⁻¹ *ᵥ Sum.elim 0 (T⁻¹ *ᵥ Pi.single i 1))
        = (T⁻¹ *ᵥ Pi.single i 1) ⬝ᵥ (T *ᵥ (T⁻¹ *ᵥ Pi.single i 1)) := by
      conv_lhs => rw [← fromBlocks_toBlocks (order r R)⁻¹]
      rw [fromBlocks_mulVec, sumElim_dotProduct_sumElim]
      simp [T]
    rw [h2, h3, sumElim_dotProduct_sumElim, zero_dotProduct, zero_add] at h1
    have h4 : form T (Pi.single i 1) = T⁻¹ i i := by
      rw [form, single_one_dotProduct, mulVec_single_one]; rfl
    linarith
  have l := log_det_le_trace pT.inv
  have tr : T⁻¹.trace ≤ Fintype.card (Fin r.n) := by
    calc T⁻¹.trace ≤ ∑ _i : Fin r.n, (1 : ℝ) := Finset.sum_le_sum fun i _ => dg i
      _ = _ := by simp
  rw [det_nonsing_inv, Ring.inverse_eq_inv', Real.log_inv] at l
  have T1 : 1 ≤ T.det := by
    have : 0 ≤ Real.log T.det := by linarith
    by_contra hn
    push Not at hn
    linarith [Real.log_neg pT.det_pos hn]
  have dR := hR.1.det_pos
  have e : R.det * T.det = (own r R).det := by rw [← det_order r R]; exact dt
  rw [← e]; nlinarith

/-- **Step 1** of copulas.rst after Theorem 8: a row seen in `k ≥ 1` series is at most
`-(log det R) / 2 + |z|² (1 - 1/k) / 2`. -/
theorem step_one (r : Row ι) (hk : 0 < r.k) {R : Matrix ι ι ℝ} (hR : Corr R) :
    Real.log (r.like R) ≤ -(Real.log R.det / 2) + (∑ i, r.seen i ^ 2) * (1 - 1 / r.k) / 2 := by
  have : Nonempty (Fin r.k) := ⟨⟨0, hk⟩⟩
  have h1 := like_le_seen r hR.1
  have h2 := Real.log_le_log hR.1.det_pos (det_le_own r hR)
  have h3 := corr_form (own_corr r hR) r.seen
  have e : r.seen ⬝ᵥ r.seen = ∑ i, r.seen i ^ 2 := by simp only [dotProduct, sq]
  rw [e, Fintype.card_fin] at h3
  linarith

/-- **Step 1**: a row seen in one series, or in none, is at most 1. -/
theorem step_one_seen (r : Row ι) (hk : r.k ≤ 1) {R : Matrix ι ι ℝ} (hR : Corr R) :
    Real.log (r.like R) ≤ 0 := by
  have h1 := like_le_seen r hR.1
  have : Subsingleton (Fin r.k) := Fin.subsingleton_iff_le_one.mpr hk
  have e : own r R = 1 := by
    ext i j
    rw [Subsingleton.elim j i, one_apply_eq]; exact (own_corr r hR).2 i
  have f : form (1 : Matrix (Fin r.k) (Fin r.k) ℝ) r.seen = ∑ i, r.seen i ^ 2 := by
    simp only [form, inv_one, one_mulVec, dotProduct, sq]
  rw [e, f, det_one, Real.log_one] at h1
  linarith

/-- The chance that a normal score is between `a` and `b`. -/
noncomputable def chance (a b : EReal) : ℝ :=
  (√(2 * Real.pi))⁻¹ * ∫ x in {x : ℝ | a < x ∧ (x : EReal) < b}, Real.exp (-(x ^ 2 / 2))

omit [Fintype ι] [DecidableEq ι] in
/-- The form with the series in another order. -/
lemma form_turned {ν κ : Type*} [Fintype ν] [DecidableEq ν] [Fintype κ] [DecidableEq κ] (Y : Matrix ν ν ℝ)
    (e : κ ≃ ν) (u : κ → ℝ) : form Y (u ∘ e.symm) = form (Y.submatrix e e) u := by
  rw [form, form, inv_submatrix_equiv, submatrix_mulVec_equiv, comp_equiv_symm_dotProduct]

/-- The integral over all numbers of a function of one of them. -/
lemma one_number {α : Type*} [Unique α] [i : Fintype α] (g : ℝ → ℝ) :
    ∫ x : α → ℝ, g (x default) = ∫ t, g t := by
  obtain rfl : i = Unique.fintype := Subsingleton.elim _ _
  exact (volume_preserving_funUnique α ℝ).integral_comp' g

omit [Fintype ι] [DecidableEq ι] in
/-- The density over a set `S` of one score, with its place as a block of its own. -/
lemma one_block {α c : Type*} [Unique α] [Fintype α] [DecidableEq α] [Fintype c] [DecidableEq c]
    {X : Matrix (α ⊕ c) (α ⊕ c) ℝ} (hX : X.PosDef) (h1 : X.toBlocks₁₁ = 1) {S : Set ℝ}
    (mS : MeasurableSet S) (iF : Integrable fun q : (α → ℝ) × (c → ℝ) =>
      S.indicator (1 : ℝ → ℝ) (q.1 default) * Real.exp (-(form X (Sum.elim q.1 q.2) / 2))) :
    ∫ q : (α → ℝ) × (c → ℝ), S.indicator (1 : ℝ → ℝ) (q.1 default)
      * Real.exp (-(form X (Sum.elim q.1 q.2) / 2))
      = √(2 * Real.pi) ^ Fintype.card c * √X.det * ∫ t in S, Real.exp (-(t ^ 2 / 2)) := by
  rw [Measure.volume_eq_prod, integral_prod _ iF]
  have f1 : ∀ x : α → ℝ, form (1 : Matrix α α ℝ) x = x default ^ 2 := fun x => by
    simp [form, dotProduct, sq]
  simp only [integral_const_mul, marginal hX, h1, det_one, Real.sqrt_one, div_one, f1]
  have := one_number (α := α) fun t => S.indicator (1 : ℝ → ℝ) t *
    (√(2 * Real.pi) ^ Fintype.card c * √X.det * Real.exp (-(t ^ 2 / 2)))
  refine this.trans ?_
  rw [← integral_const_mul, ← integral_indicator mS]
  congr 1; funext t
  by_cases h : t ∈ S <;> simp [h]

omit [Fintype ι] [DecidableEq ι] in
/-- The same with the score anywhere among the others, given a way to part the scores. -/
lemma one_parted {ν α c : Type*} [Fintype ν] [DecidableEq ν] [Unique α] [Fintype α] [DecidableEq α]
    [Fintype c] [DecidableEq c] {Y : Matrix ν ν ℝ} (hY : Y.PosDef) (e : α ⊕ c ≃ ν)
    (φ : (ν → ℝ) ≃ᵐ (α → ℝ) × (c → ℝ)) (mp : MeasurePreserving φ)
    (hφ : ∀ y, y = Sum.elim (φ y).1 (φ y).2 ∘ e.symm)
    (h1 : Y (e (Sum.inl default)) (e (Sum.inl default)) = 1) {S : Set ℝ} (mS : MeasurableSet S)
    (iF : Integrable fun y : ν → ℝ =>
      S.indicator (1 : ℝ → ℝ) (y (e (Sum.inl default))) * Real.exp (-(form Y y / 2))) :
    ∫ y : ν → ℝ, S.indicator (1 : ℝ → ℝ) (y (e (Sum.inl default))) * Real.exp (-(form Y y / 2))
      = √(2 * Real.pi) ^ Fintype.card c * √Y.det * ∫ t in S, Real.exp (-(t ^ 2 / 2)) := by
  set F : (α → ℝ) × (c → ℝ) → ℝ := fun q => S.indicator (1 : ℝ → ℝ) (q.1 default)
    * Real.exp (-(form (Y.submatrix e e) (Sum.elim q.1 q.2) / 2)) with hF
  have fe : ∀ y : ν → ℝ, S.indicator (1 : ℝ → ℝ) (y (e (Sum.inl default))) * Real.exp (-(form Y y / 2))
      = F (φ y) := fun y => by
    have a : y (e (Sum.inl default)) = (φ y).1 default := by
      conv_lhs => rw [hφ y]
      simp
    have b : form Y y = form (Y.submatrix e e) (Sum.elim (φ y).1 (φ y).2) := by
      rw [← form_turned, ← hφ y]
    rw [hF, a, b]
  simp only [fe] at iF ⊢
  have iF' : Integrable F := (mp.integrable_comp_emb φ.measurableEmbedding).mp iF
  have A1 : (Y.submatrix e e).toBlocks₁₁ = 1 := by
    ext a b
    rw [Subsingleton.elim b a, one_apply_eq, Subsingleton.elim a default]; exact h1
  rw [mp.integral_comp' F, hF, one_block (hY.submatrix e.injective) A1 mS iF', det_submatrix_equiv_self]

omit [Fintype ι] [DecidableEq ι] in
lemma one_place {ν : Type*} [Fintype ν] [DecidableEq ν] {Y : Matrix ν ν ℝ} (hY : Y.PosDef) (j : ν)
    (h1 : Y j j = 1) {S : Set ℝ} (mS : MeasurableSet S)
    (iF : Integrable fun y : ν → ℝ => S.indicator (1 : ℝ → ℝ) (y j) * Real.exp (-(form Y y / 2))) :
    ∫ y : ν → ℝ, S.indicator (1 : ℝ → ℝ) (y j) * Real.exp (-(form Y y / 2))
      = √(2 * Real.pi) ^ (Fintype.card ν - 1) * √Y.det * ∫ t in S, Real.exp (-(t ^ 2 / 2)) := by
  have un : Unique {i // i = j} := ⟨⟨⟨j, rfl⟩⟩, fun a => Subtype.ext a.2⟩
  letI : Fintype {i // i = j} := Subtype.fintype fun x => x = j
  have df : (default : {i // i = j}) = ⟨j, rfl⟩ := Subsingleton.elim _ _
  have cd : Fintype.card {i // ¬i = j} = Fintype.card ν - 1 := by
    simp [Fintype.card_subtype_compl]
  have ej : Equiv.sumCompl (· = j) (Sum.inl default) = j := by rw [df]; rfl
  have := one_parted hY (Equiv.sumCompl (· = j))
    (MeasurableEquiv.piEquivPiSubtypeProd (fun _ : ν => ℝ) (· = j))
    (volume_preserving_piEquivPiSubtypeProd (fun _ : ν => ℝ) (· = j)) (fun y => by
      funext i
      obtain ⟨s, rfl⟩ := (Equiv.sumCompl (· = j)).surjective i
      rw [Function.comp, Equiv.symm_apply_apply]
      cases s <;> rfl) (by rw [ej]; exact h1) mS (by rw [ej]; exact iF)
  rw [ej, cd] at this
  exact this

/-- **Step 1**: a row seen in no series is at most as likely as the range of any one series. -/
theorem step_one_none (r : Row ι) (hk : r.k = 0) (j : Fin r.n) {R : Matrix ι ι ℝ} (hR : Corr R) :
    r.like R ≤ chance (r.low j) (r.high j) := by
  have emp : IsEmpty (Fin r.k) := by rw [hk]; exact Fin.isEmpty
  let e : Fin r.n ≃ ι := (Equiv.emptySum (Fin r.k) (Fin r.n)).symm.trans r.who.symm
  have hY : (R.submatrix e e).PosDef := hR.1.submatrix e.injective
  let S : Set ℝ := {x : ℝ | r.low j < x ∧ (x : EReal) < r.high j}
  have mS : MeasurableSet S := (measurableSet_lt measurable_const measurable_coe_real_ereal).inter
    (measurableSet_lt measurable_coe_real_ereal measurable_const)
  have fe : ∀ y : Fin r.n → ℝ, form R (r.scores y) = form (R.submatrix e e) y := fun y => by
    have a : r.scores y = y ∘ e.symm := by
      funext i
      obtain ⟨s, rfl⟩ := e.surjective i
      simp [e, Row.scores]
    rw [a, form_turned]
  have wi : Integrable fun y : Fin r.n → ℝ =>
      S.indicator (1 : ℝ → ℝ) (y j) * Real.exp (-(form (R.submatrix e e) y / 2)) := by
    have m : AEStronglyMeasurable (fun y : Fin r.n → ℝ => S.indicator (1 : ℝ → ℝ) (y j)) :=
      ((measurable_one.indicator mS).comp (measurable_pi_apply j)).aestronglyMeasurable
    refine ((whole_integrable r hR.1).bdd_mul (c := 1) m (Filter.Eventually.of_forall fun y => ?_)).congr
      (Filter.Eventually.of_forall fun y => ?_)
    · by_cases h : y j ∈ S <;> simp [h]
    · simp only [fe]
  have s1 : r.mass R ≤ ∫ y : Fin r.n → ℝ,
      S.indicator (1 : ℝ → ℝ) (y j) * Real.exp (-(form (R.submatrix e e) y / 2)) := by
    rw [Row.mass, ← integral_indicator (box_open r).measurableSet]
    refine integral_mono ((whole_integrable r hR.1).indicator (box_open r).measurableSet) wi fun y => ?_
    have p := Real.exp_pos (-(form R (r.scores y) / 2))
    by_cases h : y ∈ r.box
    · have hj : y j ∈ S := h j
      simp only [indicator_of_mem h, indicator_of_mem hj, ← fe, Pi.one_apply, one_mul]; exact le_rfl
    · simp only [indicator_of_notMem h, ← fe]
      exact mul_nonneg (indicator_nonneg (fun _ _ => zero_le_one) _) p.le
  rw [one_place hY j (hR.2 _) mS wi, det_submatrix_equiv_self, Fintype.card_fin] at s1
  have cD : Fintype.card ι = r.n - 1 + 1 := by
    have h := Fintype.card_congr e
    rw [Fintype.card_fin] at h
    have := j.pos
    omega
  have dR := hR.1.det_pos
  have p : 0 < 2 * Real.pi := by positivity
  have q0 := Real.sqrt_pos.mpr p
  have r0 := Real.sqrt_pos.mpr dR
  have pr : (∏ i, ((√(2 * Real.pi))⁻¹ * Real.exp (-(r.seen i ^ 2 / 2)))) = 1 := Fintype.prod_empty _
  have lk : r.like R = (√((2 * Real.pi) ^ Fintype.card ι * R.det))⁻¹ * r.mass R := by
    rw [Row.like, pr, div_one]; rfl
  have sq : √((2 * Real.pi) ^ Fintype.card ι * R.det) = √(2 * Real.pi) ^ Fintype.card ι * √R.det := by
    have h : √((2 * Real.pi) ^ Fintype.card ι) = √(2 * Real.pi) ^ Fintype.card ι := by
      refine (Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)).mpr ?_
      rw [← mul_pow, Real.mul_self_sqrt p.le]
    rw [Real.sqrt_mul (by positivity), h]
  have key := mul_le_mul_of_nonneg_left s1
    (show 0 ≤ (√(2 * Real.pi) ^ Fintype.card ι * √R.det)⁻¹ by positivity)
  rw [lk, sq, chance]
  refine key.trans (le_of_eq ?_)
  rw [cD, pow_succ]
  generalize (∫ t in S, Real.exp (-(t ^ 2 / 2))) = J
  field_simp

/-! ## Step 2 -/

/-- `m` are the eigenvalues of `R⁻¹ W`: both are diagonal in the frame `B`. -/
def Eigen (W R : Matrix ι ι ℝ) (m : ι → ℝ) : Prop :=
  ∃ B : Matrix ι ι ℝ, IsUnit B.det ∧ R = B * Bᵀ ∧ W = B * Matrix.diagonal m * Bᵀ ∧ ∀ i, 0 < m i

lemma eigen_some {W R : Matrix ι ι ℝ} (hW : W.PosDef) (hR : R.PosDef) : ∃ m, Eigen W R m := by
  obtain ⟨B, m, hB, e1, e2⟩ := together hR hW.1
  exact ⟨m, B, hB, e1, e2, (diag_pos hB m).mp (e2 ▸ hW)⟩

namespace Eigen

variable {W R : Matrix ι ι ℝ} {m : ι → ℝ} (h : Eigen W R m)
include h

/-- `s W - t R` has no negative eigenvalue if no `s m - t` is negative, and the other way. -/
lemma compare (s t : ℝ) : (s • W - t • R).PosSemidef ↔ ∀ i, 0 ≤ s * m i - t := by
  obtain ⟨B, hB, e1, e2, -⟩ := h
  have e : s • W - t • R = B * Matrix.diagonal (fun i => s * m i - t) * Bᵀ := by
    have : Matrix.diagonal (fun i => s * m i - t) = s • Matrix.diagonal m - t • (1 : Matrix ι ι ℝ) := by
      ext i j; by_cases k : i = j <;> simp [k]
    rw [this, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_smul,
      Matrix.smul_mul, Matrix.mul_one, ← e1, ← e2]
  constructor
  · intro p i
    have s := share_diag hB (fun i => s * m i - t) i
    rw [← e] at s
    have := (p.conjTranspose_mul_mul_same (B⁻¹)ᵀ).diag_nonneg (i := i)
    rw [← s]; simpa [share] using this
  · intro p
    rw [e]
    have := (posSemidef_diagonal_iff.mpr p).conjTranspose_mul_mul_same Bᵀ
    simpa using this

lemma log_det : Real.log R.det = Real.log W.det - ∑ i, Real.log (m i) := by
  obtain ⟨B, hB, e1, e2, hm⟩ := h
  have b0 : B.det ^ 2 ≠ 0 := pow_ne_zero 2 hB.ne_zero
  rw [e1, e2, diag_det, Real.log_mul b0 (Finset.prod_pos fun i _ => hm i).ne',
    Real.log_prod fun i _ => (hm i).ne', det_mul, det_transpose, sq]
  ring

lemma fit_eq : fit 1 1 W R = Real.log W.det + ∑ i, (m i - Real.log (m i)) := by
  have ld := h.log_det
  obtain ⟨B, hB, e1, e2, hm⟩ := h
  have e1' : R = B * Matrix.diagonal (fun _ => (1 : ℝ)) * Bᵀ := by simpa using e1
  have tr : (R⁻¹ * W).trace = ∑ i, m i := by
    rw [e1', diag_trace hB fun _ => one_pos, e2]
    simp [share_diag hB]
  rw [fit, tr, ld, Finset.sum_sub_distrib]; ring

end Eigen

omit [Fintype ι] [DecidableEq ι] in
lemma block_order (r : Row ι) {M : Matrix ι ι ℝ} (h : M.PosSemidef) : (own r M).PosSemidef :=
  (h.submatrix r.who.symm).submatrix Sum.inl

/-- **Step 2** of copulas.rst: with all `m` between `a` and `b`, `W / b ≤ R ≤ W / a` as matrices, and so
for the blocks, and a row seen in `k` series is at most
`(k log b - log det V - a zᵀ V⁻¹ z + |z|²) / 2` with `V = W_S`. -/
theorem step_two (r : Row ι) {W R : Matrix ι ι ℝ} (hW : W.PosDef) (hR : R.PosDef) {m : ι → ℝ}
    (h : Eigen W R m) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hm : ∀ i, a ≤ m i ∧ m i ≤ b) :
    Real.log (r.like R) ≤ (r.k * Real.log b - Real.log (own r W).det - a * form (own r W) r.seen
      + ∑ i, r.seen i ^ 2) / 2 := by
  have h1 := like_le_seen r hR
  have pW := own_pos r hW
  have pR := own_pos r hR
  -- `W ≤ b R`
  have o1 : (own r R - b⁻¹ • own r W).PosSemidef := by
    have := ((h.compare (-b⁻¹) (-1)).mpr fun i => by
      have := (inv_mul_le_iff₀ hb).mpr (show m i ≤ b * 1 by linarith [(hm i).2]); linarith)
    have e : (-b⁻¹) • W - (-1 : ℝ) • R = R - b⁻¹ • W := by simp [sub_eq_add_neg, add_comm]
    rw [e] at this
    exact block_order r this
  -- `a R ≤ W`
  have o2 : (own r W - a • own r R).PosSemidef := by
    have := ((h.compare 1 a).mpr fun i => by linarith [(hm i).1])
    rw [one_smul] at this
    exact block_order r this
  have d1 : -(r.k * Real.log b) + Real.log (own r W).det ≤ Real.log (own r R).det := by
    have := det_mono (pW.smul (inv_pos.mpr hb)) pR o1
    rw [det_smul, Fintype.card_fin] at this
    have l := Real.log_le_log (mul_pos (pow_pos (inv_pos.mpr hb) _) pW.det_pos) this
    rw [Real.log_mul (by positivity) pW.det_pos.ne', Real.log_pow, Real.log_inv] at l
    linarith
  have d2 : a * form (own r W) r.seen ≤ form (own r R) r.seen := by
    have := form_anti (pR.smul ha) pW o2 r.seen
    have e : form (a • own r R) r.seen = a⁻¹ * form (own r R) r.seen := by
      have : (a • own r R)⁻¹ = a⁻¹ • (own r R)⁻¹ := by
        refine inv_eq_left_inv ?_
        rw [smul_mul_smul_comm, inv_mul_cancel₀ ha.ne', nonsing_inv_mul _ (pR.isUnit.map detMonoidHom),
          one_smul]
      rw [form, form, this, smul_mulVec, dotProduct_smul, smul_eq_mul]
    rw [e, ← div_eq_inv_mul, le_div_iff₀ ha] at this
    linarith
  linarith

/-- **Step 2**: the normal density with `R` is at most `(∏ m / a^D)^(1/2)` times that with `W / a`, and so
is the likelihood of any row. -/
theorem step_two_any (r : Row ι) {W R : Matrix ι ι ℝ} (hW : W.PosDef) (hR : R.PosDef) {m : ι → ℝ}
    (h : Eigen W R m) {a : ℝ} (ha : 0 < a) (hm : ∀ i, a ≤ m i) : Real.log (r.like R)
      ≤ Real.log (r.like (a⁻¹ • W)) + (∑ i, Real.log (m i) - Fintype.card ι * Real.log a) / 2 := by
  have pW := hW.smul (inv_pos.mpr ha)
  have o : (a⁻¹ • W - R).PosSemidef := by
    have := (h.compare a⁻¹ 1).mpr fun i => by
      have := (le_inv_mul_iff₀ ha).mpr (show a * 1 ≤ m i by linarith [hm i]); linarith
    rwa [one_smul] at this
  have ms : r.mass R ≤ r.mass (a⁻¹ • W) := by
    refine integral_mono (whole_integrable r hR).integrableOn (whole_integrable r pW).integrableOn fun y =>
      Real.exp_le_exp.mpr ?_
    linarith [form_anti hR pW o (r.scores y)]
  have l := Real.log_le_log (mass_pos r hR) ms
  rw [log_like r hR, log_like r pW, h.log_det, det_smul, Real.log_mul (by positivity) hW.det_pos.ne',
    Real.log_pow, Real.log_inv]
  linarith

/-! ## Step 3: what this leaves for the eigenvalues -/

/-- `m - s log m` is least at `s`. -/
lemma least_at {s m : ℝ} (hs : 0 < s) (hm : 0 < m) : s - s * Real.log s ≤ m - s * Real.log m := by
  have := Real.log_le_sub_one_of_pos (div_pos hm hs)
  rw [Real.log_div hm.ne' hs.ne'] at this
  have := mul_le_mul_of_nonneg_left this hs.le
  have e : s * (m / s - 1) = m - s := by field_simp
  rw [e] at this; linarith

omit [DecidableEq ι] in
/-- **Step 1, what it gives**: from `v ≤ K - (N/2) ∑ g(m)`, each `g(m) - g(s)` is at most a known number. -/
theorem room_one {N K v s : ℝ} (hN : 0 < N) (hs : 0 < s) {m : ι → ℝ} (hm : ∀ i, 0 < m i)
    (h : v ≤ K - N / 2 * ∑ i, (m i - s * Real.log (m i))) (i : ι) :
    m i - s * Real.log (m i) - (s - s * Real.log s)
      ≤ 2 * (K - v) / N - Fintype.card ι * (s - s * Real.log s) := by
  have nn : ∀ j, 0 ≤ m j - s * Real.log (m j) - (s - s * Real.log s) := fun j => by
    linarith [least_at hs (hm j)]
  have h1 := Finset.single_le_sum (fun j _ => nn j) (Finset.mem_univ i)
  rw [Finset.sum_sub_distrib] at h1
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at h1
  have h2 : ∑ i, (m i - s * Real.log (m i)) ≤ 2 * (K - v) / N := by
    rw [le_div_iff₀ hN]; linarith
  linarith

lemma falls_to_one {x y : ℝ} (hx : 0 < x) (hxy : x ≤ y) (hy : y ≤ 1) :
    y - Real.log y ≤ x - Real.log x := by
  have hy0 : 0 < y := hx.trans_le hxy
  have := Real.log_le_sub_one_of_pos (div_pos hx hy0)
  rw [Real.log_div hx.ne' hy0.ne'] at this
  have e : x / y - 1 = -((y - x) / y) := by field_simp; ring
  have : y - x ≤ (y - x) / y := by
    rw [le_div_iff₀ hy0]; nlinarith
  linarith

/-- **Step 2, what it gives**: with the least `m` at most `a' < 1`, that one takes `a' - log a' - 1` of
the room `2 (K - v) / N - D` or more. The others have at most what is left, which lowers `b`; and if
nothing is left there is no such matrix. -/
theorem room_two {N K v a' : ℝ} (hN : 0 < N) (ha' : a' ≤ 1) {m : ι → ℝ} (hm : ∀ i, 0 < m i)
    (h : v ≤ K - N / 2 * ∑ i, (m i - Real.log (m i))) {i₀ : ι} (h0 : m i₀ ≤ a') :
    0 ≤ 2 * (K - v) / N - Fintype.card ι - (a' - Real.log a' - 1) ∧
    ∀ i ≠ i₀, m i - Real.log (m i) - 1 ≤ 2 * (K - v) / N - Fintype.card ι - (a' - Real.log a' - 1) := by
  have h2 : ∑ i, (m i - Real.log (m i) - 1) ≤ 2 * (K - v) / N - Fintype.card ι := by
    rw [Finset.sum_sub_distrib]
    simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one]
    have : ∑ i, (m i - Real.log (m i)) ≤ 2 * (K - v) / N := by rw [le_div_iff₀ hN]; linarith
    linarith
  have h3 := falls_to_one (hm i₀) h0 ha'
  have nn : ∀ j, 0 ≤ m j - Real.log (m j) - 1 := fun j => gap_nonneg (hm j)
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i₀)] at h2
  refine ⟨?_, fun i hi => ?_⟩
  · have := Finset.sum_nonneg fun j (_ : j ∈ Finset.univ.erase i₀) => nn j
    linarith
  · have := Finset.single_le_sum (fun j _ => nn j) (Finset.mem_erase.mpr ⟨hi, Finset.mem_univ i⟩)
    linarith

/-- **Step 3**: if every matrix as good as the fit has all `m` at least `x 0`, and none has its least `m`
between `x j` and `x (j + 1)`, then all `m` are at least the last `x`: the hypothesis of Theorem 8. -/
theorem step_three [Nonempty ι] {W R : Matrix ι ι ℝ} {m : ι → ℝ} (h : Eigen W R m) {x : ℕ → ℝ} {k : ℕ}
    (first : ∀ i, x 0 ≤ m i)
    (none : ∀ j < k, ¬((∀ i, x j ≤ m i) ∧ ∃ i, m i ≤ x (j + 1))) : (W - x k • R).PosSemidef := by
  have key : ∀ j ≤ k, ∀ i, x j ≤ m i := by
    intro j
    induction j with
    | zero => exact fun _ => first
    | succ j ih =>
      intro hj i
      by_contra hn
      exact none j (by omega) ⟨ih (by omega), i, (not_le.mp hn).le⟩
  have := (h.compare 1 (x k)).mpr fun i => by linarith [key k le_rfl i]
  rwa [one_smul] at this

end Surpyval.CopulasCeilings

#print axioms Surpyval.CopulasCeilings.like_le_seen
#print axioms Surpyval.CopulasCeilings.step_one
#print axioms Surpyval.CopulasCeilings.step_one_seen
#print axioms Surpyval.CopulasCeilings.step_one_none
#print axioms Surpyval.CopulasCeilings.step_two
#print axioms Surpyval.CopulasCeilings.step_two_any
#print axioms Surpyval.CopulasCeilings.room_one
#print axioms Surpyval.CopulasCeilings.room_two
#print axioms Surpyval.CopulasCeilings.step_three
