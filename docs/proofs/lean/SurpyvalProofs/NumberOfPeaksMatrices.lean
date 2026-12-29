import SurpyvalProofs.NumberOfPeaksFunctions

/-!
# The chances of going from state to state are definable, for real eigenvalues

Theorem 2, 5, of `docs/proofs/number_of_peaks.rst`: the entries of `e^(t Q)` as functions of the entries of `Q` and of `t`, on any definable set of matrices whose eigenvalues are all real; and that these are so for two states, for states of which none can be come back to, for states in a row with moves between neighbours
only, and for groups of such states of which none can be come back to.

The proof is another one than that of the page. A real matrix whose eigenvalues are all real is a limit of matrices `V diag(d) V⁻¹` (`mem_closure_of_splits`), for which the exponential is `V diag(e^(t d)) V⁻¹`; and `e` of a matrix is continuous. So a formula describes it.
-/

set_option linter.unusedSimpArgs false

open Real Set Filter Topology Matrix Polynomial

namespace Surpyval.NumberOfPeaksMatrices

/-- The matrices with a basis of eigenvectors, for real eigenvalues. -/
def Diag (n : ℕ) : Set (Matrix (Fin n) (Fin n) ℝ) := {M | ∃ (V : Matrix (Fin n) (Fin n) ℝ) (d : Fin n → ℝ), IsUnit V.det ∧ M * V = V * diagonal d}

/-- A change of basis leaves the matrices, and their limits. -/
lemma closure_conj {n : ℕ} {M P : Matrix (Fin n) (Fin n) ℝ} (hP : IsUnit P.det) (h : P⁻¹ * M * P ∈ closure (Diag n)) : M ∈ closure (Diag n) := by
  have hc : Continuous fun N : Matrix (Fin n) (Fin n) ℝ => P * N * P⁻¹ := by fun_prop
  have h1 := map_mem_closure hc h (t := Diag n) fun N hN => by
    obtain ⟨V, d, hV, e⟩ := hN
    refine ⟨P * V, d, by rw [det_mul]; exact hP.mul hV, ?_⟩
    calc P * N * P⁻¹ * (P * V) = P * N * (P⁻¹ * P) * V := by simp only [Matrix.mul_assoc]
      _ = P * (N * V) := by rw [nonsing_inv_mul _ hP, Matrix.mul_one, Matrix.mul_assoc]
      _ = P * V * diagonal d := by rw [e, Matrix.mul_assoc]
  have e : P * (P⁻¹ * M * P) * P⁻¹ = M := by
    calc P * (P⁻¹ * M * P) * P⁻¹ = (P * P⁻¹) * M * (P * P⁻¹) := by simp only [Matrix.mul_assoc]
      _ = M := by rw [mul_nonsing_inv _ hP, Matrix.one_mul, Matrix.mul_one]
  rwa [e] at h1

/-- The matrix with `μ` and the row `r` on top, and `Q` below, 0 beside it. -/
def onTop {n : ℕ} (μ : ℝ) (r : Fin n → ℝ) (Q : Matrix (Fin n) (Fin n) ℝ) : Matrix (Fin (n + 1)) (Fin (n + 1)) ℝ := Matrix.of (Fin.cons (Fin.cons μ r) fun i => Fin.cons 0 (Q i))

lemma onTop_diag {n : ℕ} {μ : ℝ} {r : Fin n → ℝ} {Q V : Matrix (Fin n) (Fin n) ℝ} {d : Fin n → ℝ} (hV : IsUnit V.det) (e : Q * V = V * diagonal d) (hμ : ∀ i, d i ≠ μ) : onTop μ r Q ∈ Diag (n + 1) := by
  refine ⟨onTop 1 (fun j => (∑ k, r k * V k j) / (d j - μ)) V, Fin.cons μ d, ?_, ?_⟩
  · have : (onTop 1 (fun j => (∑ k, r k * V k j) / (d j - μ)) V).det = V.det := by
      rw [det_succ_column_zero, Fin.sum_univ_succ, Finset.sum_eq_zero fun i _ => by simp [onTop]]
      simp only [onTop, Matrix.of_apply, Fin.cons_zero, add_zero]
      norm_num
      rfl
    rw [this]; exact hV
  · have e' : ∀ i j, ∑ k, Q i k * V k j = V i j * d j := fun i j => by
      have := congrFun (congrFun e i) j
      simpa [Matrix.mul_apply, diagonal_apply] using this
    ext i j
    rw [mul_diagonal, Matrix.mul_apply, Fin.sum_univ_succ]
    refine Fin.cases ?_ (fun i => ?_) i <;> refine Fin.cases ?_ (fun j => ?_) j
    · simp [onTop]
    · have := sub_ne_zero.mpr (hμ j)
      simp only [onTop, Matrix.of_apply, Fin.cons_zero, Fin.cons_succ]
      field_simp; ring
    · simp [onTop]
    · simp only [onTop, Matrix.of_apply, Fin.cons_zero, Fin.cons_succ, zero_mul, zero_add]; exact e' i j

lemma continuous_onTop {n : ℕ} (r : Fin n → ℝ) : Continuous fun q : ℝ × Matrix (Fin n) (Fin n) ℝ => onTop q.1 r q.2 := by
  refine continuous_matrix fun i j => ?_
  refine Fin.cases ?_ (fun i => ?_) i <;> refine Fin.cases ?_ (fun j => ?_) j
  · simpa [onTop] using continuous_fst
  · simpa [onTop] using continuous_const
  · simpa [onTop] using continuous_const
  · simpa [onTop] using continuous_snd.matrix_elem i j

/-- **A real matrix whose eigenvalues are all real is a limit of such as have a basis of eigenvectors.** -/
theorem mem_closure_of_splits {n : ℕ} {M : Matrix (Fin n) (Fin n) ℝ} (h : M.charpoly.Splits) : M ∈ closure (Diag n) := by
  induction n with
  | zero => exact subset_closure ⟨1, 0, by simp, Subsingleton.elim _ _⟩
  | succ n ih =>
    -- an eigenvector
    obtain ⟨μ, hμ⟩ := h.exists_eval_eq_zero (by rw [charpoly_degree_eq_dim, Fintype.card_fin]; exact_mod_cast Nat.succ_ne_zero n)
    obtain ⟨v, hv0, hv⟩ : ∃ v : Fin (n + 1) → ℝ, v ≠ 0 ∧ M *ᵥ v = μ • v := by
      rw [eval_charpoly] at hμ
      obtain ⟨v, hv0, hv⟩ := exists_mulVec_eq_zero_iff.mpr hμ
      refine ⟨v, hv0, ?_⟩
      rw [sub_mulVec] at hv
      have := sub_eq_zero.mp hv
      rw [← this]; ext i; simp [scalar_apply, mulVec_diagonal]
    obtain ⟨i0, hi0⟩ := Function.ne_iff.mp hv0
    -- a basis that begins with it
    obtain ⟨P, hP, hP0⟩ : ∃ P : Matrix (Fin (n + 1)) (Fin (n + 1)) ℝ, IsUnit P.det ∧ ∀ i, P i 0 = v i := by
      refine ⟨((1 : Matrix (Fin (n + 1)) (Fin (n + 1)) ℝ).updateCol i0 v).submatrix id (Equiv.swap 0 i0), ?_, fun i => by simp⟩
      rw [show (((1 : Matrix (Fin (n + 1)) (Fin (n + 1)) ℝ).updateCol i0 v).submatrix id (Equiv.swap 0 i0)) = ((1 : Matrix (Fin (n + 1)) (Fin (n + 1)) ℝ).updateCol i0 v).submatrix (_root_.id) (Equiv.swap 0 i0) from rfl, det_permute']
      have : ((1 : Matrix (Fin (n + 1)) (Fin (n + 1)) ℝ).updateCol i0 v).det = v i0 := by
        rw [← cramer_apply, cramer_one]; rfl
      rw [this]
      refine IsUnit.mul ?_ (isUnit_iff_ne_zero.mpr hi0)
      exact isUnit_iff_ne_zero.mpr (by exact_mod_cast Units.ne_zero _)
    refine closure_conj hP ?_
    set N := P⁻¹ * M * P with hN
    have hcol : ∀ i, N i 0 = if i = 0 then μ else 0 := fun i => by
      have h1 : (M * P).col 0 = μ • P.col 0 := by
        have e : P.col 0 = v := funext hP0
        rw [e, ← hv, ← e]; ext i; simp [Matrix.mul_apply, mulVec, dotProduct, Matrix.col]
      have h2 : N i 0 = (P⁻¹ *ᵥ (M * P).col 0) i := by
        rw [hN, Matrix.mul_assoc]; simp [Matrix.mul_apply, mulVec, dotProduct, Matrix.col]
      have h3 : (P⁻¹ *ᵥ P.col 0) i = (P⁻¹ * P) i 0 := by simp [Matrix.mul_apply, mulVec, dotProduct, Matrix.col]
      have h4 : (P⁻¹ * P) i 0 = if i = 0 then 1 else 0 := by rw [nonsing_inv_mul _ hP]; exact Matrix.one_apply
      rw [h2, h1, mulVec_smul, Pi.smul_apply, h3, h4]
      split_ifs <;> simp
    set Q : Matrix (Fin n) (Fin n) ℝ := N.submatrix Fin.succ Fin.succ with hQ
    have hNt : N = onTop μ (fun j => N 0 j.succ) Q := by
      ext i j
      refine Fin.cases ?_ (fun i => ?_) i <;> refine Fin.cases ?_ (fun j => ?_) j
      · simp [onTop, hcol]
      · simp [onTop]
      · simp [onTop, hcol]
      · simp [onTop, hQ]
    have hcp : M.charpoly = (X - C μ) * Q.charpoly := by
      have e1 : N.charpoly = M.charpoly := by
        obtain ⟨U, hU⟩ := (isUnit_iff_isUnit_det P).mpr hP
        have := charpoly_units_conj' U M
        rw [← this, hN, ← hU]
      rw [← e1]
      unfold Matrix.charpoly
      rw [det_succ_column_zero, Fin.sum_univ_succ, Finset.sum_eq_zero fun i _ => ?_]
      · have e2 : N.charmatrix.submatrix (Fin.succAbove 0) Fin.succ = Q.charmatrix := by
          ext i j : 2
          simp only [submatrix_apply, Fin.zero_succAbove, charmatrix_apply, hQ, diagonal_apply, Fin.succ_inj]
        rw [e2]
        simp [charmatrix_apply, hcol]
      · simp [charmatrix_apply, hcol, diagonal_apply]
    have hsQ : Q.charpoly.Splits := by
      rw [hcp] at h
      exact ((splits_mul (X_sub_C_ne_zero μ) (charpoly_monic Q).ne_zero).mp h).2
    rw [hNt]
    -- first `μ` moved a little, then `Q`
    have k1 : ∀ Q' ∈ Diag n, onTop μ (fun j => N 0 j.succ) Q' ∈ closure (Diag (n + 1)) := by
      rintro Q' ⟨V, d, hV, e⟩
      have hd : μ ∈ closure (range d)ᶜ := by
        have : Dense ((range d)ᶜ) := (finite_range d).countable.dense_compl ℝ
        exact this μ
      have hc : Continuous fun μ' => onTop μ' (fun j => N 0 j.succ) Q' := (continuous_onTop _).comp (by fun_prop : Continuous fun μ' : ℝ => (μ', Q'))
      exact map_mem_closure (f := fun μ' => onTop μ' (fun j => N 0 j.succ) Q') hc hd fun μ' hμ' => onTop_diag hV e fun i h => hμ' ⟨i, h⟩
    have hc : Continuous fun Q' => onTop μ (fun j => N 0 j.succ) Q' := (continuous_onTop _).comp (by fun_prop : Continuous fun Q' : Matrix (Fin n) (Fin n) ℝ => (μ, Q'))
    have := map_mem_closure (f := fun Q' => onTop μ (fun j => N 0 j.succ) Q') hc (ih hsQ) k1
    rwa [closure_closure] at this

/-! ## The formula -/

open NumberOfPeaksTame NumberOfPeaksPrimitive NumberOfPeaksFunctions

section Exponential

attribute [local instance] Matrix.linftyOpNormedAddCommGroup Matrix.linftyOpNormedRing Matrix.linftyOpNormedAlgebra

lemma continuous_exp_matrix {n : ℕ} : Continuous fun M : Matrix (Fin n) (Fin n) ℝ => NormedSpace.exp M := NormedSpace.exp_continuous

end Exponential

/-- For a matrix with a basis of eigenvectors. -/
lemma exp_of_diag {n : ℕ} {V W : Matrix (Fin n) (Fin n) ℝ} (h : V * W = 1) (d : Fin n → ℝ) (t : ℝ) : NormedSpace.exp (t • (V * diagonal d * W)) = V * diagonal (fun i => Real.exp (t * d i)) * W := by
  have hV : IsUnit V := IsUnit.of_mul_eq_one W h
  have hW : W = V⁻¹ := (inv_eq_right_inv h).symm
  have e : t • (V * diagonal d * W) = V * diagonal (fun i => t * d i) * V⁻¹ := by
    rw [hW, ← Matrix.smul_mul, ← Matrix.mul_smul, ← diagonal_smul]; rfl
  rw [e, exp_conj V _ hV, exp_diagonal, hW]
  congr 3
  funext i
  rw [Pi.coe_exp, Real.exp_eq_exp_ℝ]

variable {L : FirstOrder.Language.{0, 0}} [L.Structure ℝ] {α : Type}

lemma defF_sum (hL : OMinimal L) {κ : Type*} (A : Finset κ) {f : κ → (α → ℝ) → ℝ} (hf : ∀ k, DefF L (f k)) : DefF L fun v => ∑ k ∈ A, f k v := by
  classical
  induction A using Finset.induction_on with
  | empty => simp only [Finset.sum_empty]; exact defF_const 0
  | insert k A hk ih => simp only [Finset.sum_insert hk]; exact defF_add hL (hf k) ih

/-- The numbers of a matrix as a list. -/
def matOf {n : ℕ} (v : Fin n × Fin n → ℝ) : Matrix (Fin n) (Fin n) ℝ := Matrix.of fun i j => v (i, j)

/-- **Theorem 2, 5** of number_of_peaks.rst. Let `𝒬` be a definable set of matrices, each with real eigenvalues only (its characteristic polynomial is a product of factors `X - μ`, `μ` real). Every entry of `e^(t Q)` is definable as a function of the entries of `Q`, in `𝒬`, and of `t`, together. (`v none` is `t`,
and `v (some (i, j))` the entry.) -/
theorem numberOfPeaks_states (hL : Good L) {n : ℕ} {𝒬 : Set (Fin n × Fin n → ℝ)} (h𝒬 : Def L 𝒬) (hreal : ∀ q ∈ 𝒬, (matOf q).charpoly.Splits) (i j : Fin n) :
    DefOn L {v : Option (Fin n × Fin n) → ℝ | v ∘ some ∈ 𝒬} fun v => NormedSpace.exp (v none • matOf (v ∘ some)) i j := by
  classical
  have ds : Def L {v : Option (Fin n × Fin n) → ℝ | v ∘ some ∈ 𝒬} := h𝒬.preimage_comp some
  refine defOn_of_graph ds ?_
  -- the variables: the matrix, `t` and the entry; how close; and `V`, `W`, `d`
  let A : Type := Option (Option (Fin n × Fin n)) ⊕ Fin 1
  let B : Type := ((Fin n × Fin n) ⊕ (Fin n × Fin n)) ⊕ Fin n
  let V : (B → ℝ) → Matrix (Fin n) (Fin n) ℝ := fun u => Matrix.of fun i k => u (Sum.inl (Sum.inl (i, k)))
  let W : (B → ℝ) → Matrix (Fin n) (Fin n) ℝ := fun u => Matrix.of fun k j => u (Sum.inl (Sum.inr (k, j)))
  let d : (B → ℝ) → Fin n → ℝ := fun u k => u (Sum.inr k)
  let near : (A → ℝ) → (B → ℝ) → Prop := fun w u => (∀ a b, ∑ k, V u a k * W u k b = if a = b then 1 else 0) ∧
    (∀ a b, (∑ k, V u a k * d u k * W u k b < w (Sum.inl (some (some (a, b)))) + w (Sum.inr 0)) ∧ (w (Sum.inl (some (some (a, b)))) < ∑ k, V u a k * d u k * W u k b + w (Sum.inr 0))) ∧
    (∑ k, V u i k * Real.exp (w (Sum.inl (some none)) * d u k) * W u k j < w (Sum.inl none) + w (Sum.inr 0)) ∧ (w (Sum.inl none) < ∑ k, V u i k * Real.exp (w (Sum.inl (some none)) * d u k) * W u k j + w (Sum.inr 0))
  have hvar : ∀ x : A ⊕ B, DefF L fun w : A ⊕ B → ℝ => w x := fun x => defF_var x
  have dnear : Def L {w : A ⊕ B → ℝ | near (w ∘ Sum.inl) (w ∘ Sum.inr)} := by
    have dexp : ∀ k, DefF L fun w : A ⊕ B → ℝ => Real.exp (w (Sum.inl (Sum.inl (some none))) * w (Sum.inr (Sum.inr k))) := fun k =>
      defF_comp hL.exp (F := fun _ (w : A ⊕ B → ℝ) => w (Sum.inl (Sum.inl (some none))) * w (Sum.inr (Sum.inr k))) fun _ => defF_mul hL.om (hvar _) (hvar _)
    have e1 : ∀ a b, DefF L fun w : A ⊕ B → ℝ => ∑ k, V (w ∘ Sum.inr) a k * W (w ∘ Sum.inr) k b := fun a b => defF_sum hL.om _ fun k => defF_mul hL.om (hvar _) (hvar _)
    have e2 : ∀ a b, DefF L fun w : A ⊕ B → ℝ => ∑ k, V (w ∘ Sum.inr) a k * d (w ∘ Sum.inr) k * W (w ∘ Sum.inr) k b := fun a b => defF_sum hL.om _ fun k => defF_mul hL.om (defF_mul hL.om (hvar _) (hvar _)) (hvar _)
    have e3 : DefF L fun w : A ⊕ B → ℝ => ∑ k, V (w ∘ Sum.inr) i k * Real.exp ((w ∘ Sum.inl) (Sum.inl (some none)) * d (w ∘ Sum.inr) k) * W (w ∘ Sum.inr) k j := defF_sum hL.om _ fun k => defF_mul hL.om (defF_mul hL.om (hvar _) (dexp k)) (hvar _)
    refine def_and (def_all_fin fun a => def_all_fin fun b => def_eq (e1 a b) (defF_const _)) (def_and (def_all_fin fun a => def_all_fin fun b => ?_) (def_and ?_ ?_))
    · exact def_and (def_lt hL.om (e2 a b) (defF_add hL.om (hvar _) (hvar _))) (def_lt hL.om (hvar _) (defF_add hL.om (e2 a b) (hvar _)))
    · exact def_lt hL.om e3 (defF_add hL.om (hvar _) (hvar _))
    · exact def_lt hL.om (hvar _) (defF_add hL.om e3 (hvar _))
  have d1 := def_ex (L := L) (p := near) dnear
  have d2 := def_all (L := L) (α := Option (Option (Fin n × Fin n))) (β := Fin 1) (p := fun w ε => 0 < ε 0 → ∃ u, near (Sum.elim w ε) u) (by
    refine def_imp (def_lt hL.om (defF_const 0) (defF_var _)) ?_
    refine (congrArg (Def L) (Set.ext fun w => ?_)).mp d1
    rw [mem_ofPred_eq, mem_ofPred_eq, Sum.elim_comp_inl_inr])
  refine (congrArg (Def L) (Set.ext fun w => ?_)).mp (def_and (ds.preimage_comp some) d2)
  change (w ∘ some ∘ some ∈ 𝒬 ∧ _) ↔ (w ∘ some ∘ some ∈ 𝒬 ∧ _)
  refine and_congr_right fun hq => ?_
  set Q := matOf (w ∘ some ∘ some) with hQ
  set t := w (some none) with ht
  -- what `near` says, with matrices
  have prod3 : ∀ (V W : Matrix (Fin n) (Fin n) ℝ) (d : Fin n → ℝ) a b, (V * diagonal d * W) a b = ∑ k, V a k * d k * W k b := fun V W d a b => by
    rw [Matrix.mul_apply]; exact Finset.sum_congr rfl fun k _ => by rw [mul_diagonal]
  have hc : Continuous fun M : Matrix (Fin n) (Fin n) ℝ => NormedSpace.exp (t • M) i j :=
    (continuous_exp_matrix.comp (continuous_const_smul t)).matrix_elem i j
  constructor
  · intro h
    change NormedSpace.exp (t • Q) i j = w none
    -- matrices with a basis of eigenvectors, nearer and nearer
    have hk : ∀ k : ℕ, ∃ u, near (Sum.elim w fun _ => 1 / ((k : ℝ) + 1)) u := fun k => h (fun _ => 1 / ((k : ℝ) + 1)) (by positivity)
    choose u hu using hk
    have hε : Tendsto (fun k : ℕ => 1 / ((k : ℝ) + 1)) atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat
    have hVW : ∀ k, V (u k) * W (u k) = 1 := fun k => by
      ext a b; rw [Matrix.mul_apply, Matrix.one_apply]; exact (hu k).1 a b
    have lim1 : Tendsto (fun k => V (u k) * diagonal (d (u k)) * W (u k)) atTop (𝓝 Q) := by
      refine tendsto_pi_nhds.mpr fun a => tendsto_pi_nhds.mpr fun b => tendsto_iff_dist_tendsto_zero.mpr ?_
      refine squeeze_zero (fun _ => dist_nonneg) (fun k => ?_) hε
      have := (hu k).2.1 a b
      rw [Real.dist_eq, prod3, abs_le]
      change (_ < Q a b + 1 / ((k : ℝ) + 1)) ∧ (Q a b < _ + 1 / ((k : ℝ) + 1)) at this
      constructor <;> linarith [this.1, this.2]
    have lim2 := (hc.tendsto Q).comp lim1
    have lim3 : Tendsto (fun k => NormedSpace.exp (t • (V (u k) * diagonal (d (u k)) * W (u k))) i j) atTop (𝓝 (w none)) := by
      rw [tendsto_iff_dist_tendsto_zero]
      refine squeeze_zero (fun _ => dist_nonneg) (fun k => ?_) hε
      have := (hu k).2.2
      rw [Real.dist_eq, exp_of_diag (hVW k), prod3, abs_le]
      change (∑ l, V (u k) i l * Real.exp (t * d (u k) l) * W (u k) l j < w none + 1 / ((k : ℝ) + 1)) ∧ (w none < ∑ l, V (u k) i l * Real.exp (t * d (u k) l) * W (u k) l j + 1 / ((k : ℝ) + 1)) at this
      constructor <;> linarith [this.1, this.2]
    exact tendsto_nhds_unique lim2 lim3
  · intro h ε hε
    have h : NormedSpace.exp (t • Q) i j = w none := h
    have hmem := mem_closure_of_splits (hreal _ hq)
    -- near `Q` all entries and that of the exponential are near
    have e1 : ∀ᶠ M in 𝓝 Q, ∀ a b, |M a b - Q a b| < ε 0 := by
      refine eventually_all.mpr fun a => eventually_all.mpr fun b => ?_
      have : ContinuousAt (fun M : Matrix (Fin n) (Fin n) ℝ => |M a b - Q a b|) Q := ((continuous_id.matrix_elem a b).sub continuous_const).abs.continuousAt
      exact this.eventually (gt_mem_nhds (by simpa using hε))
    have e2 : ∀ᶠ M : Matrix (Fin n) (Fin n) ℝ in 𝓝 Q, |NormedSpace.exp (t • M) i j - w none| < ε 0 := by
      have : ContinuousAt (fun M : Matrix (Fin n) (Fin n) ℝ => |NormedSpace.exp (t • M) i j - w none|) Q := (hc.sub continuous_const).abs.continuousAt
      exact this.eventually (gt_mem_nhds (by simpa [h] using hε))
    obtain ⟨M, ⟨V', d', hV, eM⟩, m1, m2⟩ := (mem_closure_iff_frequently.mp hmem).and_eventually (e1.and e2) |>.exists
    have hVW : V' * V'⁻¹ = 1 := mul_nonsing_inv _ hV
    have hM : M = V' * diagonal d' * V'⁻¹ := by rw [← eM, Matrix.mul_assoc, hVW, Matrix.mul_one]
    refine ⟨Sum.elim (Sum.elim (fun x => V' x.1 x.2) fun x => V'⁻¹ x.1 x.2) d', fun a b => ?_, fun a b => ?_, ?_⟩
    · have := congrFun (congrFun hVW a) b
      rw [Matrix.mul_apply, Matrix.one_apply] at this
      exact this
    · have := abs_lt.mp (m1 a b)
      rw [hM, prod3] at this
      change (∑ k, V' a k * d' k * V'⁻¹ k b < Q a b + ε 0) ∧ (Q a b < ∑ k, V' a k * d' k * V'⁻¹ k b + ε 0)
      exact ⟨by linarith [this.2], by linarith [this.1]⟩
    · have := abs_lt.mp m2
      rw [hM, exp_of_diag hVW, prod3] at this
      change (∑ k, V' i k * Real.exp (t * d' k) * V'⁻¹ k j < w none + ε 0) ∧ (w none < ∑ k, V' i k * Real.exp (t * d' k) * V'⁻¹ k j + ε 0)
      exact ⟨by linarith [this.2], by linarith [this.1]⟩

/-! ## Models with real eigenvalues only -/

/-- If the states can be put in an order in which nothing leads back from one level to a lower one, and on a level there are weights `d > 0` that balance the moves both ways (`d_i Q_ij = d_j Q_ji`), the eigenvalues are real. -/
lemma splits_of_balanced {n : ℕ} {γ : Type*} [LinearOrder γ] {Q : Matrix (Fin n) (Fin n) ℝ} {b : Fin n → γ} {d : Fin n → ℝ} (hb : Q.BlockTriangular b) (hd : ∀ i, 0 < d i) (h : ∀ i j, b i = b j → d i * Q i j = d j * Q j i) : Q.charpoly.Splits := by
  classical
  rw [hb.charpoly_eq]
  refine Splits.prod fun a _ => ?_
  -- on a level the matrix is similar to a symmetric one
  set B := Q.toSquareBlock b a with hB
  set r : {i // b i = a} → ℝ := fun i => √(d i) with hr
  have hr0 : ∀ i, 0 < r i := fun i => sqrt_pos.mpr (hd i)
  have hr2 : ∀ i, r i * r i = d i := fun i => mul_self_sqrt (hd i).le
  set D : Matrix {i // b i = a} {i // b i = a} ℝ := diagonal r with hDdef
  have hDu : IsUnit D := by
    rw [isUnit_iff_isUnit_det, det_diagonal]; exact isUnit_iff_ne_zero.mpr (Finset.prod_ne_zero_iff.mpr fun i _ => (hr0 i).ne')
  obtain ⟨U, hU⟩ := hDu
  have hDinv : D⁻¹ = diagonal fun i => (r i)⁻¹ := inv_eq_right_inv (by
    rw [hDdef, diagonal_mul_diagonal, ← diagonal_one]; congr 1; funext i; exact mul_inv_cancel₀ (hr0 i).ne')
  have hs : (D * B * D⁻¹).IsHermitian := by
    ext i j
    rw [conjTranspose_apply, star_trivial, hDinv, mul_diagonal, mul_diagonal, diagonal_mul, diagonal_mul]
    have e : d i * B i j = d j * B j i := h i j (i.2.trans j.2.symm)
    rw [← hr2, ← hr2] at e
    have := hr0 i; have := hr0 j
    field_simp
    linarith
  have e := charpoly_units_conj U B
  rw [hU] at e
  rw [← e]
  exact hs.splits_charpoly

/-- The level of the `k`-th state of a row: it rises where there is a move on and none back, and falls where there is a move back and none on. -/
noncomputable def level (on back : ℕ → ℝ) : ℕ → ℤ
  | 0 => 0
  | k + 1 => if on k = 0 then (if back k = 0 then level on back k else level on back k - 1) else (if back k = 0 then level on back k + 1 else level on back k)

/-- The weight that balances the moves both ways. -/
noncomputable def weight (on back : ℕ → ℝ) : ℕ → ℝ
  | 0 => 1
  | k + 1 => if on k = 0 ∨ back k = 0 then weight on back k else weight on back k * on k / back k

lemma weight_pos {on back : ℕ → ℝ} (h1 : ∀ k, 0 ≤ on k) (h2 : ∀ k, 0 ≤ back k) (k : ℕ) : 0 < weight on back k := by
  induction k with
  | zero => exact one_pos
  | succ k ih =>
    unfold weight
    split_ifs with h
    · exact ih
    · push Not at h
      exact div_pos (mul_pos ih (lt_of_le_of_ne (h1 k) (Ne.symm h.1))) (lt_of_le_of_ne (h2 k) (Ne.symm h.2))

/-- **Theorem 2, 5, the models.** Let the states be in groups `g`, in an order in which no group can be come back to, and let the states of a group be in a row `pos`, with moves between neighbours only. Then the eigenvalues of `Q` are real. -/
theorem numberOfPeaks_groups {n : ℕ} {γ : Type*} [LinearOrder γ] {Q : Matrix (Fin n) (Fin n) ℝ} (h0 : ∀ i j, i ≠ j → 0 ≤ Q i j) {g : Fin n → γ} (hg : ∀ i j, g j < g i → Q i j = 0) {pos : Fin n → ℕ} (hpos : ∀ i j, g i = g j → pos i = pos j → i = j)
    (hrow : ∀ i j, g i = g j → i ≠ j → pos j ≠ pos i + 1 → pos i ≠ pos j + 1 → Q i j = 0) : Q.charpoly.Splits := by
  classical
  -- the move from the `k`-th state of a group to another one, 0 if there is none
  set mv : γ → ℕ → ℕ → ℝ := fun a k l => if h : ∃ q : Fin n × Fin n, g q.1 = a ∧ g q.2 = a ∧ pos q.1 = k ∧ pos q.2 = l then Q h.choose.1 h.choose.2 else 0 with hmv
  have mv_eq : ∀ i j, g i = g j → mv (g i) (pos i) (pos j) = Q i j := fun i j e => by
    have hex : ∃ q : Fin n × Fin n, g q.1 = g i ∧ g q.2 = g i ∧ pos q.1 = pos i ∧ pos q.2 = pos j := ⟨(i, j), rfl, e.symm, rfl, rfl⟩
    have hs := hex.choose_spec
    simp only [hmv, hex, ↓reduceDIte]
    rw [hpos _ _ hs.1 hs.2.2.1, hpos _ _ (hs.2.1.trans e) hs.2.2.2]
  have mv_nonneg : ∀ a k l, k ≠ l → 0 ≤ mv a k l := fun a k l hkl => by
    simp only [hmv]
    split_ifs with h
    · refine h0 _ _ fun e => hkl ?_
      have hs := h.choose_spec
      exact hs.2.2.1.symm.trans ((congrArg pos e).trans hs.2.2.2)
    · exact le_rfl
  let on : γ → ℕ → ℝ := fun a k => mv a k (k + 1)
  let back : γ → ℕ → ℝ := fun a k => mv a (k + 1) k
  have lon : ∀ a k, 0 ≤ on a k := fun a k => mv_nonneg _ _ _ (by omega)
  have lback : ∀ a k, 0 ≤ back a k := fun a k => mv_nonneg _ _ _ (by omega)
  -- next to one another: on, and back
  have next : ∀ i j, g i = g j → pos j = pos i + 1 → on (g i) (pos i) = Q i j ∧ back (g i) (pos i) = Q j i := fun i j e hp => by
    constructor
    · have := mv_eq i j e; rwa [hp] at this
    · have := mv_eq j i e.symm; rwa [hp, ← e] at this
  refine splits_of_balanced (γ := γ ×ₗ ℤ) (b := fun i => toLex (g i, level (on (g i)) (back (g i)) (pos i))) (d := fun i => weight (on (g i)) (back (g i)) (pos i)) ?_ (fun i => weight_pos (lon _) (lback _) _) ?_
  · intro i j hlt
    rcases (Prod.Lex.toLex_lt_toLex).mp hlt with h | ⟨h, h'⟩
    · exact hg i j h
    · have h : g j = g i := h
      have h' : level (on (g j)) (back (g j)) (pos j) < level (on (g i)) (back (g i)) (pos i) := h'
      rw [h] at h'
      have hne : i ≠ j := by rintro rfl; exact lt_irrefl _ h'
      by_cases p1 : pos j = pos i + 1
      · obtain ⟨e1, e2⟩ := next i j h.symm p1
        rw [p1, level, e1, e2] at h'
        by_contra hQ
        simp only [hQ, ite_false] at h'
        split_ifs at h' <;> omega
      · by_cases p2 : pos i = pos j + 1
        · obtain ⟨e1, e2⟩ := next j i h p2
          rw [h] at e1 e2
          rw [p2, level, e1, e2] at h'
          by_contra hQ
          simp only [hQ, ite_false] at h'
          split_ifs at h' <;> omega
        · exact hrow i j h.symm hne p1 p2
  · intro i j e
    have e' := toLex.injective e
    have h : g i = g j := congrArg Prod.fst e'
    have h' : level (on (g i)) (back (g i)) (pos i) = level (on (g j)) (back (g j)) (pos j) := congrArg Prod.snd e'
    change weight (on (g i)) (back (g i)) (pos i) * Q i j = weight (on (g j)) (back (g j)) (pos j) * Q j i
    rw [← h] at h' ⊢
    -- one step, in either direction
    have step : ∀ i j, g i = g j → pos j = pos i + 1 → level (on (g i)) (back (g i)) (pos i) = level (on (g i)) (back (g i)) (pos j) → weight (on (g i)) (back (g i)) (pos i) * Q i j = weight (on (g i)) (back (g i)) (pos j) * Q j i := by
      intro i j h p1 h'
      obtain ⟨e1, e2⟩ := next i j h p1
      rw [p1, level, e1, e2] at h'
      rw [p1, weight, e1, e2]
      by_cases a1 : Q i j = 0 <;> by_cases a2 : Q j i = 0
      · rw [a1, a2]; simp
      · simp only [a1, a2, ite_true, ite_false] at h'; omega
      · simp only [a1, a2, ite_true, ite_false] at h'; omega
      · simp only [a1, a2, or_self, ite_false]; field_simp
    by_cases hij : i = j
    · subst hij; rfl
    by_cases p1 : pos j = pos i + 1
    · exact step i j h p1 h'
    · by_cases p2 : pos i = pos j + 1
      · have := step j i h.symm p2 (by rw [← h]; exact h'.symm)
        rw [← h] at this
        exact this.symm
      · rw [hrow i j h hij p1 p2, hrow j i h.symm (Ne.symm hij) p2 p1]; simp

/-- States of which none can be come back to: each is a group of its own. -/
theorem numberOfPeaks_onward {n : ℕ} {Q : Matrix (Fin n) (Fin n) ℝ} (h0 : ∀ i j, i ≠ j → 0 ≤ Q i j) {g : Fin n → ℕ} (hinj : Function.Injective g) (hg : ∀ i j, g j < g i → Q i j = 0) : Q.charpoly.Splits :=
  numberOfPeaks_groups h0 hg (pos := fun _ => 0) (fun _ _ h _ => hinj h) fun _ _ h hne => absurd (hinj h) hne

/-- States in a row, with moves between neighbours only. -/
theorem numberOfPeaks_row {n : ℕ} {Q : Matrix (Fin n) (Fin n) ℝ} (h0 : ∀ i j, i ≠ j → 0 ≤ Q i j) (hrow : ∀ i j : Fin n, i ≠ j → (j : ℕ) ≠ i + 1 → (i : ℕ) ≠ j + 1 → Q i j = 0) : Q.charpoly.Splits :=
  numberOfPeaks_groups h0 (g := fun _ => (0 : ℕ)) (fun _ _ h => absurd h (lt_irrefl _)) (pos := fun i => i) (fun _ _ _ h => Fin.ext h) fun i j _ => hrow i j

/-- Two states. -/
theorem numberOfPeaks_two {Q : Matrix (Fin 2) (Fin 2) ℝ} (h0 : ∀ i j, i ≠ j → 0 ≤ Q i j) : Q.charpoly.Splits :=
  numberOfPeaks_row h0 fun i j hij h1 h2 => by have := i.2; have := j.2; have : (i : ℕ) ≠ j := fun h => hij (Fin.ext h); omega

end Surpyval.NumberOfPeaksMatrices

#print axioms Surpyval.NumberOfPeaksMatrices.mem_closure_of_splits
#print axioms Surpyval.NumberOfPeaksMatrices.numberOfPeaks_states
#print axioms Surpyval.NumberOfPeaksMatrices.numberOfPeaks_groups
#print axioms Surpyval.NumberOfPeaksMatrices.numberOfPeaks_onward
#print axioms Surpyval.NumberOfPeaksMatrices.numberOfPeaks_row
#print axioms Surpyval.NumberOfPeaksMatrices.numberOfPeaks_two
