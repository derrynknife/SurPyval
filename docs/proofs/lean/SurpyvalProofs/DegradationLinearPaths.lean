import Mathlib

/-!
# Paths of a unit that are linear in their parameters

Theorem 13 of `degradation_joint.rst`: least squares always has a best path; it is the only one if and only if the columns of the
design are independent, and for the linear, the logarithmic, the Lloyd-Lipow and the quadratic path that is so exactly with
readings at as many different times as there are parameters.
-/

open Matrix

namespace Surpyval.DegradationLinearPaths

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-- The sum of squares of the readings `y i` about the path `X i ⬝ᵥ θ`. -/
def squaresOf (X : ι → Fin p → ℝ) (y : ι → ℝ) (θ : Fin p → ℝ) : ℝ := ∑ i, (y i - X i ⬝ᵥ θ) ^ 2

/-- A *best path*: none has a smaller sum of squares. -/
def IsBestPath (X : ι → Fin p → ℝ) (y : ι → ℝ) (θ : Fin p → ℝ) : Prop := ∀ θ', squaresOf X y θ ≤ squaresOf X y θ'

/-- The values of the path at the times, as a linear function of the parameters. -/
noncomputable def values (X : ι → Fin p → ℝ) : (Fin p → ℝ) →ₗ[ℝ] EuclideanSpace ℝ ι :=
  { toFun := fun θ => WithLp.toLp 2 fun i => X i ⬝ᵥ θ
    map_add' := fun θ θ' => by ext i; simp [dotProduct_add]
    map_smul' := fun r θ => by ext i; simp [dotProduct_smul] }

lemma squares_eq (X : ι → Fin p → ℝ) (y : ι → ℝ) (θ : Fin p → ℝ) :
    squaresOf X y θ = ‖WithLp.toLp 2 y - values X θ‖ ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq]
  exact Finset.sum_congr rfl fun i _ => by simp [values]

/-- A path is best exactly where its values are the nearest point of the flat. -/
lemma best_iff_nearest (X : ι → Fin p → ℝ) (y : ι → ℝ) (θ : Fin p → ℝ) :
    IsBestPath X y θ ↔ values X θ = (LinearMap.range (values X)).starProjection (WithLp.toLp 2 y) := by
  set K := LinearMap.range (values X) with hK
  set w : EuclideanSpace ℝ ι := WithLp.toLp 2 y with hw
  set v := K.starProjection w with hv
  have hvK : v ∈ K := by rw [hv]; exact Submodule.starProjection_apply_mem K w
  have pyth : ∀ u ∈ K, ‖w - u‖ ^ 2 = ‖w - v‖ ^ 2 + ‖v - u‖ ^ 2 := by
    intro u hu
    have h0 : inner ℝ (w - v) (v - u) = 0 := by
      have h1 : w - v ∈ Kᗮ := by rw [hv]; exact Submodule.sub_starProjection_mem_orthogonal w
      exact (Submodule.mem_orthogonal' K _).1 h1 _ (K.sub_mem hvK hu)
    have h2 := norm_add_sq_real (w - v) (v - u)
    rw [h0, mul_zero, add_zero, sub_add_sub_cancel] at h2
    exact h2
  constructor
  · intro h
    obtain ⟨θ', hθ'⟩ := hvK
    have h1 := h θ'
    rw [squares_eq, squares_eq, hθ', pyth _ ⟨θ, rfl⟩] at h1
    have h2 : ‖v - values X θ‖ ^ 2 = 0 := le_antisymm (by linarith) (sq_nonneg _)
    exact (sub_eq_zero.1 (norm_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 h2))).symm
  · intro h θ'
    rw [squares_eq, squares_eq, h, pyth _ ⟨θ', rfl⟩]
    linarith [sq_nonneg ‖v - values X θ'‖]

/-- **Theorem 13 (a best one)** of degradation_joint.rst. There is always a best path. -/
theorem linear_path_best (X : ι → Fin p → ℝ) (y : ι → ℝ) : ∃ θ, IsBestPath X y θ := by
  obtain ⟨θ, hθ⟩ : (LinearMap.range (values X)).starProjection (WithLp.toLp 2 y) ∈ LinearMap.range (values X) :=
    Submodule.starProjection_apply_mem _ _
  exact ⟨θ, (best_iff_nearest X y θ).2 hθ⟩

omit [Fintype ι] in
/-- The columns are independent when no parameters but 0 give a path that is 0 at every reading. -/
lemma columns_iff (X : ι → Fin p → ℝ) :
    LinearIndependent ℝ (fun (k : Fin p) (i : ι) => X i k) ↔ ∀ θ : Fin p → ℝ, (∀ i, X i ⬝ᵥ θ = 0) → θ = 0 := by
  rw [Fintype.linearIndependent_iff]
  constructor
  · intro h θ hθ
    ext k
    refine h θ ?_ k
    ext i
    have := hθ i
    simp only [dotProduct] at this
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply]
    rw [← this]; exact Finset.sum_congr rfl fun k _ => mul_comm _ _
  · intro h θ hθ k
    refine congrFun (h θ fun i => ?_) k
    have := congrFun hθ i
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply] at this
    simp only [dotProduct]
    rw [← this]; exact Finset.sum_congr rfl fun k _ => mul_comm _ _

/-- **Theorem 13 (the only one)** of degradation_joint.rst. It is the only one if and only if the columns of the design are
independent. -/
theorem linear_path_only_iff (X : ι → Fin p → ℝ) (y : ι → ℝ) :
    (∃! θ, IsBestPath X y θ) ↔ LinearIndependent ℝ (fun (k : Fin p) (i : ι) => X i k) := by
  rw [columns_iff]
  have ker : ∀ θ, values X θ = 0 ↔ ∀ i, X i ⬝ᵥ θ = 0 := fun θ => by
    constructor
    · intro h i; simpa [values] using congrArg (fun v : EuclideanSpace ℝ ι => v i) h
    · intro h; ext i; simpa [values] using h i
  constructor
  · rintro ⟨θ, hθ, hu⟩ d hd
    have h1 : IsBestPath X y (θ + d) := by
      rw [best_iff_nearest] at hθ ⊢
      rw [map_add, (ker d).2 hd, add_zero, hθ]
    simpa using hu _ h1
  · intro h
    obtain ⟨θ, hθ⟩ := linear_path_best X y
    refine ⟨θ, hθ, fun θ' hθ' => ?_⟩
    have h1 := (best_iff_nearest X y θ).1 hθ
    have h2 := (best_iff_nearest X y θ').1 hθ'
    exact sub_eq_zero.1 (h _ ((ker _).1 (by rw [map_sub, h1, h2, sub_self])))

/-- A path that is a polynomial with `p` coefficients in some number `w i`. -/
def powers (w : ι → ℝ) (p : ℕ) (i : ι) (k : Fin p) : ℝ := w i ^ (k : ℕ)

open Classical in
/-- Its columns are independent exactly with `p` different `w i` or more (Vandermonde). -/
theorem powers_independent_iff (w : ι → ℝ) (p : ℕ) :
    LinearIndependent ℝ (fun (k : Fin p) (i : ι) => powers w p i k) ↔ p ≤ (Finset.univ.image w).card := by
  rw [columns_iff]
  have value : ∀ (θ : Fin p → ℝ) i, powers w p i ⬝ᵥ θ = (∑ k : Fin p, Polynomial.monomial (k : ℕ) (θ k)).eval (w i) := by
    intro θ i
    simp only [dotProduct, powers, Polynomial.eval_finsetSum, Polynomial.eval_monomial]
    exact Finset.sum_congr rfl fun k _ => mul_comm _ _
  have coeff : ∀ (θ : Fin p → ℝ) (k : Fin p), (∑ j : Fin p, Polynomial.monomial (j : ℕ) (θ j)).coeff k = θ k := by
    intro θ k
    rw [Polynomial.finsetSum_coeff]
    refine (Finset.sum_eq_single k (fun j _ hj => ?_) (by simp)).trans (by simp)
    exact Finsupp.single_eq_of_ne fun h => hj (Fin.ext h.symm)
  have deg : ∀ θ : Fin p → ℝ, (∑ j : Fin p, Polynomial.monomial (j : ℕ) (θ j)).degree < p := fun θ => by
    refine (Polynomial.degree_sum_le _ _).trans_lt ((Finset.sup_lt_iff (WithBot.bot_lt_coe p)).2 fun j _ => ?_)
    exact (Polynomial.degree_monomial_le _ _).trans_lt (WithBot.coe_lt_coe.2 j.2)
  constructor
  · intro h
    by_contra hlt
    push Not at hlt
    -- the polynomial that is 0 at every `w i`
    let P : Polynomial ℝ := ∏ x ∈ Finset.univ.image w, (Polynomial.X - Polynomial.C x)
    have hmonic : P.Monic := Polynomial.monic_prod_of_monic _ _ fun x _ => Polynomial.monic_X_sub_C x
    have hdeg : P.natDegree = (Finset.univ.image w).card := by
      simp only [P]
      rw [Polynomial.natDegree_prod_of_monic _ _ fun x _ => Polynomial.monic_X_sub_C x]
      simp
    have h0 : (fun k : Fin p => P.coeff k) = 0 := by
      refine h _ fun i => ?_
      have hsum : ∑ k : Fin p, Polynomial.monomial (k : ℕ) (P.coeff k) = P := by
        rw [Fin.sum_univ_eq_sum_range (fun k => Polynomial.monomial k (P.coeff k)) p]
        exact (P.as_sum_range' p (by rw [hdeg]; exact hlt)).symm
      rw [value, hsum]
      simp only [P, Polynomial.eval_prod]
      exact Finset.prod_eq_zero (Finset.mem_image_of_mem w (Finset.mem_univ i)) (by simp)
    have h1 : P.coeff P.natDegree = 0 := congrFun h0 ⟨P.natDegree, by rw [hdeg]; exact hlt⟩
    rw [hmonic.coeff_natDegree] at h1
    exact one_ne_zero h1
  · intro hle θ hθ
    have h0 : (∑ j : Fin p, Polynomial.monomial (j : ℕ) (θ j)) = 0 := by
      refine Polynomial.eq_zero_of_degree_lt_of_eval_finset_eq_zero (Finset.univ.image w)
        ((deg θ).trans_le (by exact_mod_cast hle)) fun x hx => ?_
      obtain ⟨i, _, rfl⟩ := Finset.mem_image.1 hx
      rw [← value]; exact hθ i
    ext k
    rw [← coeff θ k, h0]; simp

open Classical in
/-- **Theorem 13 (as many different times as parameters)** of degradation_joint.rst. The best linear path `a + b x`, logarithmic path
`a + b log x`, Lloyd-Lipow path `a + b / x` (with `-b` for `b`) and quadratic path `a + b x + c x²` is the only one exactly with
readings at 2, 2, 2 and 3 different times or more; times are above 0 for the logarithm and the inverse. -/
theorem linear_path_times (x y : ι → ℝ) :
    ((∃! θ, IsBestPath (powers x 2) y θ) ↔ 2 ≤ (Finset.univ.image x).card) ∧
    ((∀ i, 0 < x i) → ((∃! θ, IsBestPath (powers (fun i => Real.log (x i)) 2) y θ) ↔ 2 ≤ (Finset.univ.image x).card)) ∧
    ((∀ i, 0 < x i) → ((∃! θ, IsBestPath (powers (fun i => (x i)⁻¹) 2) y θ) ↔ 2 ≤ (Finset.univ.image x).card)) ∧
    ((∃! θ, IsBestPath (powers x 3) y θ) ↔ 3 ≤ (Finset.univ.image x).card) := by
  have key : ∀ (f : ℝ → ℝ), (∀ i j, f (x i) = f (x j) → x i = x j) →
      (Finset.univ.image fun i => f (x i)).card = (Finset.univ.image x).card := by
    intro f hf
    have : (Finset.univ.image fun i => f (x i)) = (Finset.univ.image x).image f := by rw [Finset.image_image]; rfl
    rw [this]
    refine Finset.card_image_of_injOn fun a ha b hb h => ?_
    obtain ⟨i, _, rfl⟩ := Finset.mem_image.1 (Finset.mem_coe.1 ha)
    obtain ⟨j, _, rfl⟩ := Finset.mem_image.1 (Finset.mem_coe.1 hb)
    exact hf i j h
  refine ⟨?_, fun hx => ?_, fun hx => ?_, ?_⟩
  · rw [linear_path_only_iff, powers_independent_iff]
  · rw [linear_path_only_iff, powers_independent_iff,
      key Real.log fun i j h => Real.log_injOn_pos (Set.mem_Ioi.2 (hx i)) (Set.mem_Ioi.2 (hx j)) h]
  · rw [linear_path_only_iff, powers_independent_iff, key (fun x => x⁻¹) fun i j h => inv_injective h]
  · rw [linear_path_only_iff, powers_independent_iff]

end Surpyval.DegradationLinearPaths

#print axioms Surpyval.DegradationLinearPaths.linear_path_best
#print axioms Surpyval.DegradationLinearPaths.linear_path_only_iff
#print axioms Surpyval.DegradationLinearPaths.linear_path_times
