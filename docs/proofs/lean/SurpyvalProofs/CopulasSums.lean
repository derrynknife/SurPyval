import SurpyvalProofs.CopulasWalk

/-!
# Log-likelihoods that fall apart, and a ceiling over a box

`docs/proofs/copulas.rst`, Theorems 10, 11 and 13: a vine whose later trees are independence, a
dependence that differs by group, and the bound on a box of coefficients.
-/

open Set Matrix Finset

namespace Surpyval.CopulasSums

/-- `p` is a best answer for `f`: nothing is higher. -/
def Best {α : Type*} (f : α → ℝ) (p : α) : Prop := ∀ q, f q ≤ f p

section Apart

variable {J : Type*} [Fintype J] [DecidableEq J] {Θ : J → Type*}

/-- A sum of functions of separate parameters is highest exactly where each is. -/
lemma best_apart (f : ∀ j, Θ j → ℝ) (p : ∀ j, Θ j) :
    Best (fun q : ∀ j, Θ j => ∑ j, f j (q j)) p ↔ ∀ j, Best (f j) (p j) := by
  constructor
  · intro h j t
    have := h (Function.update p j t)
    beta_reduce at this
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j),
      ← Finset.add_sum_erase _ _ (Finset.mem_univ j)] at this
    have e : ∑ i ∈ Finset.univ.erase j, f i (Function.update p j t i)
        = ∑ i ∈ Finset.univ.erase j, f i (p i) :=
      Finset.sum_congr rfl fun i hi => by
        rw [Function.update_of_ne (Finset.ne_of_mem_erase hi)]
    rw [e, Function.update_self] at this
    linarith
  · exact fun h q => Finset.sum_le_sum fun j _ => h j (q j)

lemma exists_best_apart (f : ∀ j, Θ j → ℝ) :
    (∃ p, Best (fun q : ∀ j, Θ j => ∑ j, f j (q j)) p) ↔ ∀ j, ∃ t, Best (f j) t := by
  simp only [best_apart]
  exact ⟨fun ⟨p, hp⟩ j => ⟨p j, hp j⟩, fun h => ⟨fun j => (h j).choose, fun j => (h j).choose_spec⟩⟩

end Apart

/-! ## Theorem 10 -/

/-- The log-likelihood of a vine on rows seen in every series: the pairs of the first tree, whose
arguments are the row's own probabilities, and those of the later trees, whose arguments depend on
the parameters `p` of the first. `c j t u v` is the density of the pair `j` at its parameter `t`. -/
noncomputable def vineLik {I S J L : Type*} [Fintype I] [Fintype J] [Fintype L] {Θ : J → Type*}
    (n : I → ℝ) (u : I → S → ℝ) (ends : J → S × S) (c : ∀ j, Θ j → ℝ → ℝ → ℝ)
    (later : L → ℝ → ℝ → ℝ) (args : L → I → (∀ j, Θ j) → ℝ × ℝ) (p : ∀ j, Θ j) : ℝ :=
  ∑ i, n i * (∑ j, Real.log (c j (p j) (u i (ends j).1) (u i (ends j).2))
    + ∑ l, Real.log (later l (args l i p).1 (args l i p).2))

/-- The log-likelihood of one pair of the first tree by itself. -/
noncomputable def pairLik {I S : Type*} [Fintype I] {Θ : Type*} (n : I → ℝ) (u : I → S → ℝ)
    (e : S × S) (c : Θ → ℝ → ℝ → ℝ) (t : Θ) : ℝ :=
  ∑ i, n i * Real.log (c t (u i e.1) (u i e.2))

section Vine

variable {I S J L : Type*} [Fintype I] [Fintype J] [DecidableEq J] [Fintype L] {Θ : J → Type*}
  (n : I → ℝ) (u : I → S → ℝ) (ends : J → S × S) (c : ∀ j, Θ j → ℝ → ℝ → ℝ)
  (later : L → ℝ → ℝ → ℝ) (args : L → I → (∀ j, Θ j) → ℝ × ℝ)

omit [DecidableEq J] in
lemma vineLik_apart (ind : ∀ l a b, later l a b = 1) (p : ∀ j, Θ j) :
    vineLik n u ends c later args p = ∑ j, pairLik n u (ends j) (c j) (p j) := by
  simp only [vineLik, pairLik, ind, Real.log_one, Finset.sum_const_zero, add_zero, Finset.mul_sum]
  exact Finset.sum_comm

/-- **Theorem 10** of copulas.rst. Let every pair after the first tree be the independence copula,
with the density 1, and every row be seen in every series. A point is a best answer of the vine
exactly if each of its parts is one of its pair. -/
theorem vine_best (ind : ∀ l a b, later l a b = 1) (p : ∀ j, Θ j) :
    Best (vineLik n u ends c later args) p ↔ ∀ j, Best (pairLik n u (ends j) (c j)) (p j) := by
  rw [show vineLik n u ends c later args = _ from
    funext (vineLik_apart n u ends c later args ind)]
  exact best_apart (fun j => pairLik n u (ends j) (c j)) p

/-- **Theorem 10** of copulas.rst: there is a best answer exactly if each pair has one. -/
theorem vine_best_iff (ind : ∀ l a b, later l a b = 1) :
    (∃ p, Best (vineLik n u ends c later args) p) ↔
      ∀ j, ∃ t, Best (pairLik n u (ends j) (c j)) t := by
  rw [show vineLik n u ends c later args = _ from
    funext (vineLik_apart n u ends c later args ind)]
  exact exists_best_apart fun j => pairLik n u (ends j) (c j)

omit [DecidableEq J] in
/-- **Theorem 10** of copulas.rst: if each pair is within `g j` of its best, the vine is within the
sum of these. -/
theorem vine_within (ind : ∀ l a b, later l a b = 1) (p : ∀ j, Θ j) (g : J → ℝ)
    (h : ∀ j t, pairLik n u (ends j) (c j) t ≤ pairLik n u (ends j) (c j) (p j) + g j) :
    ∀ q, vineLik n u ends c later args q ≤ vineLik n u ends c later args p + ∑ j, g j := by
  intro q
  rw [vineLik_apart n u ends c later args ind, vineLik_apart n u ends c later args ind,
    ← Finset.sum_add_distrib]
  exact Finset.sum_le_sum fun j _ => h j (q j)

end Vine

/-! ## Theorem 11 -/

section Groups

variable {I Q : Type*} [Fintype I] [Fintype Q] [DecidableEq Q]

/-- The log-likelihood of rows whose dependence follows covariates: row `i` has `r i` of its own
number `w i ⬝ᵥ g`, and the weight `n i`. -/
noncomputable def followLik (n : I → ℝ) (r : I → ℝ → ℝ) (w : I → Q → ℝ) (g : Q → ℝ) : ℝ :=
  ∑ i, n i * r i (w i ⬝ᵥ g)

/-- That of the rows whose covariates are `v`, all at one number. -/
noncomputable def groupLik (n : I → ℝ) (r : I → ℝ → ℝ) (w : I → Q → ℝ) (v : Q → ℝ) (t : ℝ) : ℝ :=
  open Classical in ∑ i with w i = v, n i * r i t

variable (n : I → ℝ) (r : I → ℝ → ℝ) (w : I → Q → ℝ)

omit [DecidableEq Q] in
lemma followLik_groups (g : Q → ℝ) :
    followLik n r w g = ∑ v : range w, groupLik n r w v (v.1 ⬝ᵥ g) := by
  classical
  simp only [followLik, groupLik]
  rw [← Finset.sum_fiberwise (s := Finset.univ) (g := fun i => (⟨w i, i, rfl⟩ : range w))]
  refine Finset.sum_congr rfl fun v _ => ?_
  refine Finset.sum_congr ?_ fun i hi => ?_
  · ext i; simp [Subtype.ext_iff]
  · rw [(Finset.mem_filter.mp hi).2]

/-- With as many different rows as columns, and full rank, each group's number is free. -/
lemma groups_free (count : (range w).ncard = Fintype.card Q)
    (full : Submodule.span ℝ (range w) = ⊤) (t : range w → ℝ) :
    ∃ g : Q → ℝ, ∀ v : range w, v.1 ⬝ᵥ g = t v := by
  classical
  have hc : Fintype.card (range w) = Module.finrank ℝ (Q → ℝ) := by
    rw [Module.finrank_fintype_fun_eq_card, ← count, Set.ncard_eq_toFinset_card',
      Set.toFinset_card]
  have li : LinearIndependent ℝ (fun v : range w => (v : Q → ℝ)) :=
    linearIndependent_of_top_le_span_of_card_eq_finrank (by rw [Subtype.range_coe, full]) hc
  let b := Module.Basis.mk li (by rw [Subtype.range_coe, full])
  let F : (Q → ℝ) →ₗ[ℝ] ℝ := b.constr ℝ t
  refine ⟨fun q => F (Pi.single q 1), fun v => ?_⟩
  have h1 : F v.1 = t v := by
    have e : b v = v.1 := by simp [b]
    rw [← e]
    exact b.constr_basis ℝ t v
  rw [← h1]
  conv_rhs => rw [← Finset.univ_sum_single v.1]
  rw [map_sum]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [show (Pi.single q (v.1 q) : Q → ℝ) = v.1 q • Pi.single q 1 by
    rw [← Pi.single_smul]; simp, map_smul, smul_eq_mul]

/-- **Theorem 11** of copulas.rst. Let the design have as many different rows as columns, and full
rank. There is a best answer exactly if each group of equal rows, on its own, has one at a finite
number. -/
theorem copulas_groups_best_iff (count : (range w).ncard = Fintype.card Q)
    (full : Submodule.span ℝ (range w) = ⊤) :
    (∃ g, Best (followLik n r w) g) ↔ ∀ v ∈ range w, ∃ t, Best (groupLik n r w v) t := by
  classical
  have free := groups_free w count full
  constructor
  · rintro ⟨g, hg⟩ v hv
    refine ⟨v ⬝ᵥ g, ?_⟩
    have : Best (fun q : range w → ℝ => ∑ v, groupLik n r w v.1 (q v)) (fun v => v.1 ⬝ᵥ g) := by
      intro q
      obtain ⟨g', hg'⟩ := free q
      have := hg g'
      rw [followLik_groups, followLik_groups] at this
      simpa only [hg'] using this
    exact (best_apart (Θ := fun _ : range w => ℝ) (fun v => groupLik n r w v.1) _).mp this ⟨v, hv⟩
  · intro h
    choose! t ht using h
    obtain ⟨g, hg⟩ := free fun v => t v.1
    refine ⟨g, fun q => ?_⟩
    rw [followLik_groups, followLik_groups]
    exact Finset.sum_le_sum fun v _ => by rw [hg v]; exact ht v.1 v.2 _

omit [DecidableEq Q] in
/-- **Theorem 11** of copulas.rst: ceilings of the groups add up. -/
theorem copulas_groups_ceiling (M : (Q → ℝ) → ℝ) (h : ∀ v ∈ range w, ∀ t, groupLik n r w v t ≤ M v)
    (g : Q → ℝ) : followLik n r w g ≤ ∑ v : range w, M v := by
  rw [followLik_groups]
  exact Finset.sum_le_sum fun v _ => h v.1 v.2 _

/-! ## Theorem 13 -/

/-- **Theorem 13** of copulas.rst, first part. On a convex set `B` of coefficients let `K i` be at
least the second derivative of row `i` in its number. The log-likelihood at `g + h` is at most its
value at `g`, its slope along `h` and half of the quadratic form of `∑ n K w wᵀ` at `h`. -/
theorem box_ceiling {B : Set (Q → ℝ)} (hB : Convex ℝ B) {r1 r2 : I → ℝ → ℝ} {K : I → ℝ}
    (hn : ∀ i, 0 ≤ n i) (d1 : ∀ i t, HasDerivAt (r i) (r1 i t) t)
    (d2 : ∀ i t, HasDerivAt (r1 i) (r2 i t) t) (hK : ∀ i, ∀ g ∈ B, r2 i (w i ⬝ᵥ g) ≤ K i)
    {g h : Q → ℝ} (hg : g ∈ B) (hgh : g + h ∈ B) :
    followLik n r w (g + h) ≤ followLik n r w g
      + (∑ i, (n i * r1 i (w i ⬝ᵥ g)) • w i) ⬝ᵥ h
      + (1 / 2) * (h ⬝ᵥ (∑ i, (n i * K i) • vecMulVec (w i) (w i)) *ᵥ h) := by
  have line : ∀ i t, w i ⬝ᵥ (g + t • h) = w i ⬝ᵥ g + t * (w i ⬝ᵥ h) := by
    intro i t; simp [dotProduct_add, dotProduct_smul]
  have inn : ∀ i t, HasDerivAt (fun t : ℝ => w i ⬝ᵥ g + t * (w i ⬝ᵥ h)) (w i ⬝ᵥ h) t := by
    intro i t; simpa using ((hasDerivAt_id t).mul_const (w i ⬝ᵥ h)).const_add (w i ⬝ᵥ g)
  have one : ∀ i, r i (w i ⬝ᵥ (g + h)) ≤ r i (w i ⬝ᵥ g) + r1 i (w i ⬝ᵥ g) * (w i ⬝ᵥ h)
      + K i * (w i ⬝ᵥ h) ^ 2 / 2 := by
    intro i
    have T : CopulasWalk.Twice (fun t => r i (w i ⬝ᵥ g + t * (w i ⬝ᵥ h)))
        (fun t => r1 i (w i ⬝ᵥ g + t * (w i ⬝ᵥ h)) * (w i ⬝ᵥ h))
        (fun t => r2 i (w i ⬝ᵥ g + t * (w i ⬝ᵥ h)) * (w i ⬝ᵥ h) * (w i ⬝ᵥ h)) 0 (0 + 1) :=
      ⟨fun y _ => ((d1 i _).comp y (inn i y)).hasDerivWithinAt,
       fun y _ => (((d2 i _).comp y (inn i y)).mul_const _).hasDerivWithinAt⟩
    have := (CopulasWalk.copulas_cell T (K := K i * (w i ⬝ᵥ h) ^ 2) (fun y hy => by
      have hy' : y ∈ Icc (0 : ℝ) 1 := by simpa using hy
      have mem : g + y • h ∈ B := by
        have := hB hg hgh (a := 1 - y) (b := y) (by linarith [hy'.2]) hy'.1 (by ring)
        convert this using 1
        ext q; simp; ring
      have := hK i _ mem
      rw [line] at this
      nlinarith [sq_nonneg (w i ⬝ᵥ h)]) le_rfl le_rfl (r := 1) ⟨by norm_num, le_rfl⟩).1
    have e : w i ⬝ᵥ (g + h) = w i ⬝ᵥ g + 1 * (w i ⬝ᵥ h) := by simpa using line i 1
    rw [e]
    simpa using this
  have e1 : (∑ i, (n i * r1 i (w i ⬝ᵥ g)) • w i) ⬝ᵥ h
      = ∑ i, n i * (r1 i (w i ⬝ᵥ g) * (w i ⬝ᵥ h)) := by
    rw [sum_dotProduct]
    exact Finset.sum_congr rfl fun i _ => by rw [smul_dotProduct, smul_eq_mul]; ring
  have e2 : h ⬝ᵥ (∑ i, (n i * K i) • vecMulVec (w i) (w i)) *ᵥ h
      = ∑ i, n i * (K i * (w i ⬝ᵥ h) ^ 2) := by
    rw [sum_mulVec, dotProduct_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [smul_mulVec, dotProduct_smul, vecMulVec_mulVec, smul_eq_mul]
    simp only [op_smul_eq_smul, dotProduct_smul, smul_eq_mul]
    rw [dotProduct_comm h (w i)]
    ring
  rw [e1, e2, followLik, followLik, Finset.mul_sum, ← Finset.sum_add_distrib,
    ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have := mul_le_mul_of_nonneg_left (one i) (hn i)
  linarith

/-- **Theorem 13** of copulas.rst, second part. Where all eigenvalues of the symmetric matrix `M`
are negative, `Gᵀ h + ½ hᵀ M h` is at most `½ Gᵀ (-M)⁻¹ G`. -/
theorem quadratic_ceiling {M : Matrix Q Q ℝ} (hM : (-M).PosDef) (G h : Q → ℝ) :
    G ⬝ᵥ h + (1 / 2) * (h ⬝ᵥ M *ᵥ h) ≤ (1 / 2) * (G ⬝ᵥ (-M)⁻¹ *ᵥ G) := by
  set A := -M with hA
  have hU : IsUnit A.det := hM.det_pos.ne'.isUnit
  have sym : Aᵀ = A := by simpa [IsHermitian, conjTranspose_eq_transpose_of_trivial] using hM.1
  set z := A⁻¹ *ᵥ G with hz
  have hAz : A *ᵥ z = G := by rw [hz, mulVec_mulVec, mul_nonsing_inv _ hU, one_mulVec]
  have h0 : 0 ≤ (h - z) ⬝ᵥ A *ᵥ (h - z) := by
    simpa using hM.posSemidef.dotProduct_mulVec_nonneg (h - z)
  have s : z ⬝ᵥ A *ᵥ h = G ⬝ᵥ h := by
    rw [dotProduct_mulVec, ← mulVec_transpose, sym, hAz]
  have hM' : M = -A := by simp [hA]
  rw [mulVec_sub, hAz, sub_dotProduct, dotProduct_sub, dotProduct_sub, s] at h0
  rw [hM', neg_mulVec, dotProduct_neg]
  have c1 : h ⬝ᵥ G = G ⬝ᵥ h := dotProduct_comm _ _
  have c2 : z ⬝ᵥ G = G ⬝ᵥ z := dotProduct_comm _ _
  linarith

end Groups

end Surpyval.CopulasSums

#print axioms Surpyval.CopulasSums.vine_best
#print axioms Surpyval.CopulasSums.vine_best_iff
#print axioms Surpyval.CopulasSums.vine_within
#print axioms Surpyval.CopulasSums.copulas_groups_best_iff
#print axioms Surpyval.CopulasSums.copulas_groups_ceiling
#print axioms Surpyval.CopulasSums.box_ceiling
#print axioms Surpyval.CopulasSums.quadratic_ceiling
