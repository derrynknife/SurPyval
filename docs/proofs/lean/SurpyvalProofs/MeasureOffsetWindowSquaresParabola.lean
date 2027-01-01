import SurpyvalProofs.MeasureOffsetWindowSquaresRules
import SurpyvalProofs.MeasureWindowCells

/-!
# A Weibull with an offset fitted by least squares to units seen through windows: a parabola below, for any number of numbers

What Theorem 47, parts 1 and 2, of `docs/proofs/other_measures.rst` (section "An offset, and units seen through windows") takes from Theorem 41, part 2, whose proof is for three numbers: here for a function
`f` of any `n` numbers, over a box with finite sides at each point of which it is twice differentiable (`Bends`).

* `parabola_below_any`: `f ≥ f(o) + q · ε + ε · T_μ ε / 2 - Σ (|r j| + r j ε j) - n μ / 2`, with `o` the middle, the numbers measured in halves of their ranges, `q` the slopes at `o`, the second
  derivatives within `D` of `M`, `T = M - diag (Σ_l D j l)`, `T_μ = T + μ I` with no eigenvalue below 0, `r = q + T_μ ε`, and any `ε`.
* `slope_over_box`: each slope is within `Σ_l B j l δ l` of that at `o`, with `B` at least the largest sizes of the second derivatives and `δ` the halves.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.MeasureOffsetWindowSquares

set_option linter.unusedSectionVars false
set_option autoImplicit false

section Lines

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {f : E → ℝ} {x : E} {g : E → ℝ} {H : E → E → ℝ}

/-- The slope is the derivative, and the second derivative is the slope of the slope. -/
lemma Bends.derivs (h : Bends f x g H) : (HasFDerivAt f (fderiv ℝ f x) x ∧ ∀ u, fderiv ℝ f x u = g u) ∧
    ∃ B : E →L[ℝ] E →L[ℝ] ℝ, HasFDerivAt (fderiv ℝ f) B x ∧ ∀ u v, B u v = H u v := by
  obtain ⟨G, B, h1, h2, h3, h4⟩ := h
  have e : fderiv ℝ f =ᶠ[𝓝 x] G := by filter_upwards [h1] with y hy using hy.fderiv
  have e0 : fderiv ℝ f x = G x := e.self_of_nhds
  exact ⟨⟨by rw [e0]; exact h1.self_of_nhds, fun u => by rw [e0, h3]⟩, B, h2.congr_of_eventuallyEq e, h4⟩

/-- A second derivative does not ask for the order. -/
lemma Bends.symm (h : Bends f x g H) (u v : E) : H u v = H v u := by
  obtain ⟨G, B, h1, h2, h3, h4⟩ := h
  rw [← h4, ← h4]; exact second_derivative_symmetric_of_eventually h1 h2 u v

/-- Along a line. -/
lemma Bends.line {o z : E} {t : ℝ} (h : Bends f (o + t • z) g H) :
    HasDerivAt (fun t : ℝ => f (o + t • z)) (fderiv ℝ f (o + t • z) z) t ∧ ∀ w, HasDerivAt (fun t : ℝ => fderiv ℝ f (o + t • z) w) (H z w) t := by
  obtain ⟨⟨h1, -⟩, B, h2, h3⟩ := h.derivs
  have l : HasDerivAt (fun t : ℝ => o + t • z) z t := by simpa using ((hasDerivAt_id t).smul_const z).const_add o
  refine ⟨h1.comp_hasDerivAt t l, fun w => ?_⟩
  have := ((ContinuousLinearMap.apply ℝ ℝ w).hasFDerivAt.comp (o + t • z) h2).comp_hasDerivAt t l
  refine (this.congr_deriv ?_)
  simp [h3]

end Lines

variable {n : ℕ}

/-- The unit step of the `j` th number. -/
noncomputable def unit (j : Fin n) : Fin n → ℝ := Pi.single j 1

lemma unit_self (j : Fin n) : unit j j = 1 := Pi.single_eq_same j 1
lemma unit_ne {j l : Fin n} (h : l ≠ j) : unit j l = 0 := Pi.single_eq_of_ne h 1

/-- The box between `lo` and `hi`, its middle, and the halves of its sides. -/
def Within (lo hi y : Fin n → ℝ) : Prop := ∀ j, y j ∈ Icc (lo j) (hi j)
noncomputable def middle (lo hi : Fin n → ℝ) : Fin n → ℝ := fun j => (lo j + hi j) / 2
noncomputable def halves (lo hi : Fin n → ℝ) : Fin n → ℝ := fun j => (hi j - lo j) / 2

/-- `T_μ = M - diag (Σ_l D j l) + μ I`. -/
noncomputable def loweredBy (M D : Matrix (Fin n) (Fin n) ℝ) (μ : ℝ) : Matrix (Fin n) (Fin n) ℝ := M - diagonal (fun j => ∑ l, D j l) + μ • 1

/-- `a + q · ε + ε · T ε / 2 - Σ (|r j| + r j ε j) - n μ / 2` with `r = q + T ε`. -/
noncomputable def floorOf (a : ℝ) (q : Fin n → ℝ) (T : Matrix (Fin n) (Fin n) ℝ) (μ : ℝ) (ε : Fin n → ℝ) : ℝ :=
  a + q ⬝ᵥ ε + 1 / 2 * (ε ⬝ᵥ (T *ᵥ ε)) - ∑ j, (|(q + T *ᵥ ε) j| + (q + T *ᵥ ε) j * ε j) - n / 2 * μ

lemma lowered_low {H M D : Matrix (Fin n) (Fin n) ℝ} (hH : ∀ j l, H j l = H l j) (hM : ∀ j l, M j l = M l j) (h : ∀ j l, |H j l - M j l| ≤ D j l) (μ : ℝ) (y : Fin n → ℝ) :
    y ⬝ᵥ (loweredBy M D μ *ᵥ y) - μ * ∑ j, y j ^ 2 ≤ ∑ j, ∑ l, H j l * y j * y l := by
  have e : y ⬝ᵥ (loweredBy M D μ *ᵥ y) = ∑ j, ∑ l, M j l * y j * y l - ∑ j, ∑ l, D j l * y j ^ 2 + μ * ∑ j, y j ^ 2 := by
    simp only [loweredBy, add_mulVec, sub_mulVec, dotProduct_add, dotProduct_sub, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul]
    congr 1
    · congr 1
      · simp only [dotProduct, mulVec, Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun l _ => by ring
      · simp only [dotProduct, mulVec_diagonal, Finset.sum_mul]
        exact Finset.sum_congr rfl fun j _ => by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun l _ => by ring
    · congr 1; exact Finset.sum_congr rfl fun j _ => by ring
  -- what the difference can take away
  have swap : ∑ j, ∑ l, |H j l - M j l| * y l ^ 2 = ∑ j, ∑ l, |H j l - M j l| * y j ^ 2 := by
    rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun l _ => by rw [hH, hM]
  have one : ∑ j, ∑ l, (H j l - M j l) * y j * y l ≥ -∑ j, ∑ l, |H j l - M j l| * y j ^ 2 := by
    have : -∑ j, ∑ l, |H j l - M j l| * y j ^ 2 = ∑ j, ∑ l, -(|H j l - M j l| * ((y j ^ 2 + y l ^ 2) / 2)) := by
      have a : ∑ j, ∑ l, |H j l - M j l| * ((y j ^ 2 + y l ^ 2) / 2) = (∑ j, ∑ l, |H j l - M j l| * y j ^ 2 + ∑ j, ∑ l, |H j l - M j l| * y l ^ 2) / 2 := by
        rw [← Finset.sum_add_distrib, Finset.sum_div]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [← Finset.sum_add_distrib, Finset.sum_div]; exact Finset.sum_congr rfl fun l _ => by ring
      simp only [Finset.sum_neg_distrib]; rw [a, swap]; ring
    rw [this]
    refine Finset.sum_le_sum fun j _ => Finset.sum_le_sum fun l _ => ?_
    have a := neg_abs_le ((H j l - M j l) * (y j * y l))
    rw [abs_mul, abs_mul] at a
    have b := mul_nonneg (abs_nonneg (H j l - M j l)) (sq_nonneg (|y j| - |y l|))
    rw [sub_sq, sq_abs, sq_abs] at b
    linarith
  have two : ∑ j, ∑ l, |H j l - M j l| * y j ^ 2 ≤ ∑ j, ∑ l, D j l * y j ^ 2 :=
    Finset.sum_le_sum fun j _ => Finset.sum_le_sum fun l _ => mul_le_mul_of_nonneg_right (h j l) (sq_nonneg _)
  have three : ∑ j, ∑ l, (H j l - M j l) * y j * y l = ∑ j, ∑ l, H j l * y j * y l - ∑ j, ∑ l, M j l * y j * y l := by
    rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun j _ => by rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun l _ => by ring
  rw [e]; linarith

lemma tangent_under {a μ : ℝ} {q ε y : Fin n → ℝ} {T : Matrix (Fin n) (Fin n) ℝ} (hT : T.PosSemidef) (hy : ∀ j, |y j| ≤ 1) :
    floorOf a q T μ ε ≤ a + q ⬝ᵥ y + 1 / 2 * (y ⬝ᵥ (T *ᵥ y)) - n / 2 * μ := by
  have n0 := hT.dotProduct_mulVec_nonneg (y - ε)
  rw [star_trivial] at n0
  have sym : ε ⬝ᵥ (T *ᵥ y) = y ⬝ᵥ (T *ᵥ ε) := by
    have t : Tᵀ = T := by have := hT.1; rwa [Matrix.IsHermitian, conjTranspose_eq_transpose_of_trivial] at this
    rw [dotProduct_mulVec, ← mulVec_transpose, t, dotProduct_comm]
  rw [mulVec_sub, sub_dotProduct, dotProduct_sub, dotProduct_sub, sym] at n0
  have r : -∑ j, |(q + T *ᵥ ε) j| ≤ (q + T *ᵥ ε) ⬝ᵥ y := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_le_sum fun j _ => ?_
    have k := neg_abs_le ((q + T *ᵥ ε) j * y j)
    rw [abs_mul] at k
    have := mul_le_mul_of_nonneg_left (hy j) (abs_nonneg ((q + T *ᵥ ε) j))
    linarith
  have e : ∑ j, (|(q + T *ᵥ ε) j| + (q + T *ᵥ ε) j * ε j) = ∑ j, |(q + T *ᵥ ε) j| + (q + T *ᵥ ε) ⬝ᵥ ε := Finset.sum_add_distrib
  rw [floorOf, e]
  rw [add_dotProduct] at r ⊢
  have c1 : (T *ᵥ ε) ⬝ᵥ y = y ⬝ᵥ (T *ᵥ ε) := dotProduct_comm _ _
  have c2 : (T *ᵥ ε) ⬝ᵥ ε = ε ⬝ᵥ (T *ᵥ ε) := dotProduct_comm _ _
  rw [c1] at r; rw [c2]
  linarith

section Box

variable {lo hi y : Fin n → ℝ}

lemma by_units (z : Fin n → ℝ) : z = ∑ j, z j • unit j := by
  ext l; simp [unit, Finset.sum_apply, Pi.single_apply]

lemma linear_by_units (A : (Fin n → ℝ) →L[ℝ] ℝ) (z : Fin n → ℝ) : A z = ∑ j, z j * A (unit j) := by
  conv_lhs => rw [by_units z]
  simp only [map_sum, map_smul, smul_eq_mul]

lemma second_by_units (Q : (Fin n → ℝ) →L[ℝ] (Fin n → ℝ) →L[ℝ] ℝ) (z w : Fin n → ℝ) : Q z w = ∑ j, z j * Q (unit j) w := linear_by_units (Q.flip w) z

/-- A point of the box, in halves of the sides from the middle. -/
lemma in_halves (h : Within lo hi y) : ∃ z : Fin n → ℝ, (∀ j, |z j| ≤ 1) ∧ y = middle lo hi + fun j => halves lo hi j * z j := by
  have part : ∀ j, ∃ z, |z| ≤ 1 ∧ y j - middle lo hi j = halves lo hi j * z := fun j => by
    obtain ⟨h1, h2⟩ := h j
    have hd : |y j - middle lo hi j| ≤ halves lo hi j := by rw [middle, halves, abs_le]; constructor <;> linarith
    rcases ((abs_nonneg _).trans hd).eq_or_lt with k | k
    · exact ⟨0, by simp, by rw [← k] at hd; rw [abs_nonpos_iff.mp hd, ← k, zero_mul]⟩
    · exact ⟨(y j - middle lo hi j) / halves lo hi j, by rw [abs_div, abs_of_pos k]; exact (div_le_one k).mpr hd, by field_simp⟩
  choose z h1 h2 using part
  exact ⟨z, h1, by ext j; simp only [Pi.add_apply, ← h2 j]; ring⟩

/-- **The inside of a box**, where a side with no length is held: strictly between the ends of each other side. -/
def Inner (lo hi y : Fin n → ℝ) : Prop := ∀ j, (lo j = hi j ∧ y j = lo j) ∨ (lo j < y j ∧ y j < hi j)

/-- The numbers, with those of the sides of no length held. -/
noncomputable def hold (lo hi y : Fin n → ℝ) : Fin n → ℝ := fun j => if lo j = hi j then lo j else y j

lemma Inner.within (h : Inner lo hi y) : Within lo hi y := fun j => by
  rcases h j with ⟨e, q⟩ | ⟨q1, q2⟩
  · rw [q]; exact ⟨le_rfl, e.le⟩
  · exact ⟨q1.le, q2.le⟩

lemma Inner.held (h : Inner lo hi y) : hold lo hi y = y := by
  ext j; rw [hold]; split_ifs with e
  · rcases h j with ⟨-, q⟩ | ⟨q1, q2⟩
    · exact q.symm
    · exact absurd (q1.trans q2) (e ▸ lt_irrefl _)
  · rfl

/-- From a point inside on to any point of the box, all but the last is inside. -/
lemma Inner.toward {x : Fin n → ℝ} (hx : Inner lo hi x) (hy : Within lo hi y) {t : ℝ} (h0 : 0 ≤ t) (h1 : t < 1) : Inner lo hi (x + t • (y - x)) := fun j => by
  obtain ⟨y1, y2⟩ := hy j
  simp only [Pi.add_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul]
  rcases hx j with ⟨e, q⟩ | ⟨q1, q2⟩
  · left; rw [← e] at y2; rw [q, le_antisymm y2 y1]; exact ⟨e, by ring⟩
  · right; constructor <;> nlinarith

lemma inner_convex : Convex ℝ {y | Inner lo hi y} := by
  refine convex_iff_add_mem.mpr fun x hx y hy a b a0 b0 ab => ?_
  rcases b0.eq_or_lt with rfl | b0
  · rw [add_zero] at ab; rw [ab, one_smul, zero_smul, add_zero]; exact hx
  rcases a0.eq_or_lt with rfl | a0
  · rw [zero_add] at ab; rw [ab, one_smul, zero_smul, zero_add]; exact hy
  have e : a • x + b • y = x + b • (y - x) := by rw [smul_sub, ← sub_eq_iff_eq_add.mpr ab.symm, sub_smul, one_smul]; abel
  rw [e]; exact Inner.toward hx (Inner.within hy) b0.le (by linarith)

lemma middle_inner (h : Within lo hi y) : Inner lo hi (middle lo hi) := fun j => by
  rcases ((h j).1.trans (h j).2).eq_or_lt with e | e
  · left; exact ⟨e, by rw [middle, ← e]; ring⟩
  · right; rw [middle]; constructor <;> linarith

lemma within_convex : Convex ℝ {y | Within lo hi y} := by
  have : {y | Within lo hi y} = Set.pi univ fun j => Icc (lo j) (hi j) := by ext; simp only [Within, mem_ofPred_eq, Set.mem_pi, mem_univ, true_imp_iff]
  rw [this]; exact convex_pi fun j _ => convex_Icc _ _

variable {I : Set (Fin n → ℝ)} (hI : Convex ℝ I) (mid : middle lo hi ∈ I) (sub : ∀ y ∈ I, Within lo hi y)

variable {f : (Fin n → ℝ) → ℝ} {g : (Fin n → ℝ) → (Fin n → ℝ) → ℝ} {H : (Fin n → ℝ) → (Fin n → ℝ) → (Fin n → ℝ) → ℝ}

include hI mid sub in
/-- **The parabola below, for any number of numbers**, over a convex part `I` of the box that has its middle: the box, or its inside. -/
theorem parabola_below_any (hf : ∀ y ∈ I, Bends f y (g y) (H y)) {M D : Matrix (Fin n) (Fin n) ℝ} {μ : ℝ} (hμ : 0 ≤ μ)
    (hM : ∀ y ∈ I, ∀ j l, |halves lo hi j * halves lo hi l * H y (unit j) (unit l) - M j l| ≤ D j l) (hT : (loweredBy M D μ).PosSemidef) (ε : Fin n → ℝ)
    (hy : y ∈ I) : floorOf (f (middle lo hi)) (fun j => halves lo hi j * g (middle lo hi) (unit j)) (loweredBy M D μ) μ ε ≤ f y := by
  obtain ⟨z, z1, ez⟩ := in_halves (sub y hy)
  set o := middle lo hi with ho
  set δ := halves lo hi with hδ
  set d : Fin n → ℝ := fun j => δ j * z j with hd
  have dy : y - o = d := by rw [ez]; simp
  have way : ∀ t ∈ Icc (0 : ℝ) 1, o + t • d ∈ I := fun t ht => by have := hI.add_smul_sub_mem mid hy ht; rwa [dy] at this
  have d1 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => f (o + t • d)) (fderiv ℝ f (o + t • d) d) t := fun t ht => (hf _ (way t ht)).line.1
  have d2 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => fderiv ℝ f (o + t • d) d) (H (o + t • d) d d) t := fun t ht => (hf _ (way t ht)).line.2 d
  have sym : ∀ j l, M j l = M l j := fun j l => by
    have a := hT.1.apply l j
    rcases eq_or_ne j l with rfl | n
    · rfl
    · simpa [loweredBy, diagonal_apply, one_apply, n, n.symm] using a
  have le : ∑ j, z j ^ 2 ≤ n := by
    have : ∑ j : Fin n, z j ^ 2 ≤ ∑ _j : Fin n, (1 : ℝ) := Finset.sum_le_sum fun j _ => (sq_le_one_iff_abs_le_one _).mpr (z1 j)
    simpa using this
  have low : ∀ t ∈ Icc (0 : ℝ) 1, z ⬝ᵥ (loweredBy M D μ *ᵥ z) - n * μ ≤ H (o + t • d) d d := fun t ht => by
    have B := hf _ (way t ht)
    have a := lowered_low (H := fun j l => δ j * δ l * H (o + t • d) (unit j) (unit l)) (fun j l => by rw [B.symm]; ring) sym (hM _ (way t ht)) μ z
    have e : H (o + t • d) d d = ∑ j, ∑ l, δ j * δ l * H (o + t • d) (unit j) (unit l) * z j * z l := by
      obtain ⟨-, Q, -, q⟩ := B.derivs
      rw [← q, second_by_units]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [linear_by_units, Finset.mul_sum]
      exact Finset.sum_congr rfl fun l _ => by rw [q]; simp only [hd]; ring
    rw [e]
    have := mul_le_mul_of_nonneg_left le hμ
    linarith
  have key := MeasureWindowCells.line_low d1 d2 low
  refine (tangent_under (a := f o) (μ := μ) (q := fun j => δ j * g o (unit j)) (ε := ε) hT z1).trans ?_
  have e1 : f (o + (1 : ℝ) • d) = f y := by rw [one_smul, ← dy]; congr 1; abel
  have e2 : fderiv ℝ f (o + (0 : ℝ) • d) d = (fun j => δ j * g o (unit j)) ⬝ᵥ z := by
    have m := (hf o (by have := way 0 ⟨le_rfl, zero_le_one⟩; rwa [zero_smul, add_zero] at this)).derivs.1.2
    rw [zero_smul, add_zero, linear_by_units]
    exact Finset.sum_congr rfl fun j _ => by rw [m]; simp only [hd]; ring
  have e3 : f (o + (0 : ℝ) • d) = f o := by rw [zero_smul, add_zero]
  rw [e1, e2, e3] at key
  linarith

include hI mid sub in
/-- **Theorem 47, part 2, the first bound, for any function**: over the box each slope is within `Σ_l B j l δ l` of that at the middle. -/
theorem slope_over_box (hf : ∀ y ∈ I, Bends f y (g y) (H y)) (j : Fin n) {B : Fin n → ℝ} (hB : ∀ y ∈ I, ∀ l, |H y (unit j) (unit l)| ≤ B l) (hy : y ∈ I) :
    |g y (unit j) - g (middle lo hi) (unit j)| ≤ ∑ l, B l * halves lo hi l := by
  obtain ⟨z, z1, ez⟩ := in_halves (sub y hy)
  set o := middle lo hi with ho
  set δ := halves lo hi with hδ
  set d : Fin n → ℝ := fun j => δ j * z j with hd
  have dy : y - o = d := by rw [ez]; simp
  have way : ∀ t ∈ Icc (0 : ℝ) 1, o + t • d ∈ I := fun t ht => by have := hI.add_smul_sub_mem mid hy ht; rwa [dy] at this
  have δ0 : ∀ l, 0 ≤ δ l := fun l => by have := (sub y hy l).1.trans (sub y hy l).2; rw [hδ, halves]; linarith
  have der : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => fderiv ℝ f (o + t • d) (unit j)) (H (o + t • d) d (unit j)) t := fun t ht => (hf _ (way t ht)).line.2 _
  have bound : ∀ t ∈ Ico (0 : ℝ) 1, ‖H (o + t • d) d (unit j)‖ ≤ ∑ l, B l * δ l := fun t ht => by
    have ht := Ico_subset_Icc_self ht
    obtain ⟨-, Q, -, q⟩ := (hf _ (way t ht)).derivs
    rw [Real.norm_eq_abs, ← q, second_by_units]
    simp only [q]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun l _ => ?_)
    have a := hB _ (way t ht) l
    rw [(hf _ (way t ht)).symm] at a
    rw [abs_mul, hd, abs_mul, abs_of_nonneg (δ0 l), mul_comm]
    exact mul_le_mul a (mul_le_of_le_one_right (δ0 l) (z1 l)) (mul_nonneg (δ0 l) (abs_nonneg _)) ((abs_nonneg _).trans a)
  have := norm_image_sub_le_of_norm_deriv_le_segment_01' (fun t ht => (der t ht).hasDerivWithinAt) bound
  have at1 : o + (1 : ℝ) • d = y := by rw [one_smul, ← dy]; abel
  have at0 : o + (0 : ℝ) • d = o := by rw [zero_smul, add_zero]
  rw [at1, at0, (hf y hy).derivs.1.2, (hf o (by have := way 0 ⟨le_rfl, zero_le_one⟩; rwa [at0] at this)).derivs.1.2, Real.norm_eq_abs] at this
  exact this

/-- **There always is a `μ`** for which `T_μ` has no eigenvalue below 0. -/
theorem some_mu_for {M D : Matrix (Fin n) (Fin n) ℝ} (hM : ∀ j l, M j l = M l j) : ∃ μ, 0 ≤ μ ∧ (loweredBy M D μ).PosSemidef := by
  set T := M - diagonal (fun j => ∑ l, D j l) with hT
  have sym : ∀ j l, T j l = T l j := fun j l => by
    rcases eq_or_ne j l with rfl | q
    · rfl
    · simp only [hT, Matrix.sub_apply, diagonal_apply, q, q.symm, ite_false, hM j l]
  refine ⟨∑ j, ∑ l, |T j l|, Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _, ?_⟩
  change (T + _ • 1).PosSemidef
  refine Matrix.PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun y => ?_
  · ext j l
    simp only [conjTranspose_apply, star_trivial, Matrix.add_apply, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul, sym l j, eq_comm]
  · have e : y ⬝ᵥ (T *ᵥ y) = ∑ j, ∑ l, T j l * (y j * y l) := by
      simp only [dotProduct, mulVec, Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun l _ => by ring
    have e2 : (∑ j, ∑ l, |T j l|) * (y ⬝ᵥ y) = ∑ j, ∑ l, |T j l| * (y ⬝ᵥ y) := by rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun j _ => Finset.sum_mul _ _ _
    rw [star_trivial, add_mulVec, dotProduct_add, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul, e, e2, ← Finset.sum_add_distrib]
    refine Finset.sum_nonneg fun j _ => ?_
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_nonneg fun l _ => ?_
    have one : ∀ j, y j ^ 2 ≤ y ⬝ᵥ y := fun j => by
      rw [dotProduct]; refine le_trans (by rw [sq]) (Finset.single_le_sum (f := fun j => y j * y j) (fun i _ => mul_self_nonneg _) (Finset.mem_univ j))
    have a := neg_abs_le (T j l * (y j * y l))
    rw [abs_mul] at a
    have b : |y j * y l| ≤ y ⬝ᵥ y := abs_le.mpr ⟨by nlinarith [sq_nonneg (y j + y l), one j, one l], by nlinarith [sq_nonneg (y j - y l), one j, one l]⟩
    have c := mul_le_mul_of_nonneg_left b (abs_nonneg (T j l))
    linarith

/-- For a real matrix "no eigenvalue below 0" and `PosSemidef` are the same. -/
theorem no_eigenvalue_below {T : Matrix (Fin n) (Fin n) ℝ} (hT : T.IsHermitian) : T.PosSemidef ↔ ∀ j, 0 ≤ hT.eigenvalues j := hT.posSemidef_iff_eigenvalues_nonneg

end Box

end Surpyval.MeasureOffsetWindowSquares
