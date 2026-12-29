import SurpyvalProofs.DegradationWiener

/-!
# The Wiener process: exactly when there is a best answer

Theorem 8 of `degradation_joint.rst`, with the definitions of `DegradationWiener.lean`. The stresses are measured from
their mean (`centred z`).
-/

open Filter Topology Set Matrix Real

namespace Surpyval.DegradationWienerExists

open Surpyval.DegradationDirections Surpyval.DegradationWiener

variable {ι : Type*} [Fintype ι] {q : ℕ} {y t : ι → ℝ} {z s : ι → Fin q → ℝ}

open Classical in
/-- `F`: the increments that are not 0. -/
noncomputable def moved (y : ι → ℝ) : Finset ι := Finset.univ.filter fun j => y j ≠ 0

/-- `j` is in `G`: it has a weight above 0 in some mix, with weights of at least 0, of the stresses of the increments
that are not 0, whose sum is 0. -/
def Balanced (y : ι → ℝ) (s : ι → Fin q → ℝ) (j : ι) : Prop :=
  j ∈ moved y ∧ ∃ l : ι → ℝ, (∀ i ∈ moved y, 0 ≤ l i) ∧ ∑ i ∈ moved y, l i • s i = 0 ∧ 0 < l j

open Classical in
/-- `G`. -/
noncomputable def balanced (y : ι → ℝ) (s : ι → Fin q → ℝ) : Finset ι := Finset.univ.filter fun j => Balanced y s j

/-- *The stresses span*: no `(c, d) ≠ 0` has `c + d ⬝ᵥ z j = 0` for every `j`. -/
def Spans (z : ι → Fin q → ℝ) : Prop := ∀ (c : ℝ) (d : Fin q → ℝ), (∀ j, c + d ⬝ᵥ z j = 0) → c = 0 ∧ d = 0

lemma mem_moved {j : ι} : j ∈ moved y ↔ y j ≠ 0 := by classical simp [moved]

lemma mem_balanced {j : ι} : j ∈ balanced y s ↔ Balanced y s j := by classical simp [balanced]

lemma Spans.centred [Nonempty ι] (h : Spans z) (d : Fin q → ℝ) (hd : ∀ j, d ⬝ᵥ centred z j = 0) : d = 0 := by
  refine (h (-(d ⬝ᵥ ((Fintype.card ι : ℝ)⁻¹ • ∑ i, z i))) d fun j => ?_).2
  have := hd j
  rw [DegradationWiener.centred, dotProduct_sub] at this
  linarith

lemma balanced_subset : balanced y s ⊆ moved y := fun _ h => (mem_balanced.mp h).1

/-- One direction is above 0 on `F` without `G`, and 0 on `G`. -/
lemma exists_way (y : ι → ℝ) (s : ι → Fin q → ℝ) : ∃ d : Fin q → ℝ, (∀ j ∈ moved y, 0 ≤ d ⬝ᵥ s j) ∧
    ∃ l : ι → ℝ, (∀ j ∈ moved y, 0 ≤ l j) ∧ ∑ j ∈ moved y, l j • s j = 0 ∧ (∀ j ∈ moved y, (0 < l j ↔ d ⬝ᵥ s j = 0)) ∧
      ∀ j ∈ moved y, (j ∈ balanced y s ↔ d ⬝ᵥ s j = 0) := by
  obtain ⟨d, l, h1, h2, h3, h4⟩ := split_by_directions (moved y) s
  refine ⟨d, h1, l, h2, h3, h4, fun j hj => ⟨fun h => ?_, fun h => ?_⟩⟩
  · obtain ⟨-, m, m1, m2, m3⟩ := mem_balanced.mp h
    have h5 : ∑ i ∈ moved y, m i * (d ⬝ᵥ s i) = 0 := by
      have := congrArg (d ⬝ᵥ ·) m2
      simp only [dotProduct_sum, dotProduct_zero, dotProduct_smul, smul_eq_mul] at this
      exact this
    have h6 := (Finset.sum_eq_zero_iff_of_nonneg fun i hi => mul_nonneg (m1 i hi) (h1 i hi)).mp h5 j hj
    exact (mul_eq_zero.mp h6).resolve_left m3.ne'
  · exact mem_balanced.mpr ⟨hj, l, h2, h3, (h4 j hj).mpr h⟩

/-- The sum of squares needs only the increments that are not 0. -/
lemma squares_moved (g : Fin q → ℝ) : squares Finset.univ y t s g = squares (moved y) y t s g := by
  refine (Finset.sum_subset (Finset.subset_univ _) fun j _ hj => ?_).symm
  have : y j = 0 := by_contra fun h => hj (mem_moved.mpr h)
  simp [this]

lemma coef_pos (ht : ∀ j, 0 < t j) {j : ι} (hj : j ∈ moved y) : 0 < y j ^ 2 / t j :=
  div_pos (by have := mem_moved.mp hj; positivity) (ht j)

/-- Along the direction of `exists_way` what is not in `G` goes to 0. -/
lemma squares_along {d : Fin q → ℝ} (h1 : ∀ j ∈ moved y, 0 ≤ d ⬝ᵥ s j)
    (h2 : ∀ j ∈ moved y, (j ∈ balanced y s ↔ d ⬝ᵥ s j = 0)) (g : Fin q → ℝ) :
    Tendsto (fun x : ℝ => squares Finset.univ y t s (g + x • d)) atTop (𝓝 (squares (balanced y s) y t s g)) := by
  classical
  have h3 : squares (balanced y s) y t s g = ∑ j ∈ moved y,
      if j ∈ balanced y s then y j ^ 2 / t j * exp (-(g ⬝ᵥ s j)) else 0 := by
    rw [squares, expSum, ← Finset.sum_subset (balanced_subset (y := y) (s := s)) fun j _ hj => by simp [hj]]
    exact Finset.sum_congr rfl fun j hj => by simp [hj]
  simp only [squares_moved]
  rw [h3]
  simp only [squares, expSum]
  refine tendsto_finsetSum _ fun j hj => ?_
  by_cases hb : j ∈ balanced y s
  · have : ∀ x : ℝ, (g + x • d) ⬝ᵥ s j = g ⬝ᵥ s j := fun x => by
      rw [add_dotProduct, smul_dotProduct, (h2 j hj).mp hb, smul_zero, add_zero]
    simp only [this, hb, ite_true]
    exact tendsto_const_nhds
  · have hpos : 0 < d ⬝ᵥ s j := lt_of_le_of_ne (h1 j hj) fun h => hb ((h2 j hj).mpr h.symm)
    simp only [hb, ite_false]
    have : Tendsto (fun x : ℝ => exp (-((g + x • d) ⬝ᵥ s j))) atTop (𝓝 0) := by
      refine tendsto_exp_atBot.comp ?_
      simp only [add_dotProduct, smul_dotProduct, smul_eq_mul, neg_add]
      exact tendsto_atBot_add_const_left _ _ (tendsto_neg_atTop_atBot.comp (tendsto_id.atTop_mul_const hpos))
    simpa using this.const_mul (y j ^ 2 / t j)

/-- **Theorem 8**, the second sentence of (a), of degradation_joint.rst: `G` is empty exactly if some direction is above 0
at every increment that is not 0. -/
theorem balanced_empty_iff : (∀ j, ¬Balanced y s j) ↔ ∃ d : Fin q → ℝ, ∀ j, y j ≠ 0 → 0 < d ⬝ᵥ s j := by
  constructor
  · intro h
    obtain ⟨d, h1, -, -, -, -, h2⟩ := exists_way y s
    refine ⟨d, fun j hj => ?_⟩
    have hj := mem_moved.mpr hj
    exact lt_of_le_of_ne (h1 j hj) fun h0 => h j (mem_balanced.mp ((h2 j hj).mpr h0.symm))
  · rintro ⟨d, hd⟩ j ⟨hj, l, h1, h2, h3⟩
    have h5 : ∑ i ∈ moved y, l i * (d ⬝ᵥ s i) = 0 := by
      have := congrArg (d ⬝ᵥ ·) h2
      simp only [dotProduct_sum, dotProduct_zero, dotProduct_smul, smul_eq_mul] at this
      exact this
    have h6 := (Finset.sum_eq_zero_iff_of_nonneg fun i hi =>
      mul_nonneg (h1 i hi) (hd i (mem_moved.mp hi)).le).mp h5 j hj
    exact (mul_pos h3 (hd j (mem_moved.mp hj))).ne' h6

/-- **Theorem 8 (a)** of degradation_joint.rst. If `G` is empty there is no best answer. -/
theorem wiener_none_if_unbalanced [Nonempty ι] (ht : ∀ j, 0 < t j) (hS : ∀ g, 0 < left y t (centred z) g)
    (hG : ∀ j, ¬Balanced y (centred z) j) : ¬∃ mu v g, IsWienerBest y t z mu v g := by
  rw [wiener_best_iff_least ht hS]
  rintro ⟨g, hg⟩
  obtain ⟨d, h1, -, -, -, -, h2⟩ := exists_way y (centred z)
  have h3 := squares_along (t := t) h1 h2 0
  have h4 : balanced y (centred z) = ∅ := Finset.eq_empty_of_forall_notMem fun j hj => hG j (mem_balanced.mp hj)
  rw [h4] at h3
  simp only [squares, expSum, Finset.sum_empty] at h3
  obtain ⟨x, hx⟩ := (h3.eventually_lt_const (hS g)).exists
  have h5 := hg (0 + x • d)
  have h6 : left y t (centred z) (0 + x • d) ≤ squares Finset.univ y t (centred z) (0 + x • d) :=
    sub_le_self _ (div_nonneg (sq_nonneg _) (allTime_nonneg ht _))
  simp only [squares, expSum] at h6
  linarith

/-- The first sentence of **Theorem 8** of degradation_joint.rst: with `S = 0` on some clock there is no best answer. -/
theorem wiener_none_if_exact [Nonempty ι] (ht : ∀ j, 0 < t j) {g : Fin q → ℝ} (hS : left y t (centred z) g = 0) :
    ¬∃ mu v g, IsWienerBest y t z mu v g := by
  rintro ⟨mu, v, g', -, hb⟩
  obtain ⟨m, w, hw, h⟩ := wiener_no_limit_if_exact ht (centred_sum z) g hS (wienerLogLik y t z mu v g')
  set e := exp (g ⬝ᵥ ((Fintype.card ι : ℝ)⁻¹ • ∑ i, z i)) with he
  have he0 : 0 < e := exp_pos _
  have h1 := hb (m / e) (w / e) g (div_pos hw he0)
  rw [wienerLogLik_centred (m / e), ← he, div_mul_cancel₀ _ he0.ne', div_mul_cancel₀ _ he0.ne'] at h1
  linarith

/-- `A_G` has a least value where `G` is not empty (the second statement of Theorem 8 (c); for an empty `G` it is 0
everywhere), and it is above 0. -/
theorem balanced_least (ht : ∀ j, 0 < t j) (y : ι → ℝ) (s : ι → Fin q → ℝ) :
    ∃ g, ∀ g', squares (balanced y s) y t s g ≤ squares (balanced y s) y t s g' := by
  refine exponentials_least (fun j hj => coef_pos ht (balanced_subset hj)) s fun d hd j hj => ?_
  obtain ⟨_, -, l, h1, h2, h3, h4⟩ := exists_way y s
  have h5 : ∑ i ∈ balanced y s, l i * (d ⬝ᵥ s i) = 0 := by
    have := congrArg (d ⬝ᵥ ·) h2
    simp only [dotProduct_sum, dotProduct_zero, dotProduct_smul, smul_eq_mul] at this
    rw [Finset.sum_subset balanced_subset fun i hi hn => ?_]
    · exact this
    · have : l i = 0 := le_antisymm (not_lt.mp fun h => hn ((h4 i hi).mpr ((h3 i hi).mp h))) (h1 i hi)
      rw [this, zero_mul]
  have h6 := (Finset.sum_eq_zero_iff_of_nonneg fun i hi =>
    mul_nonneg (h1 i (balanced_subset hi)) (hd i hi)).mp h5 j hj
  have hl : 0 < l j := (h3 j (balanced_subset hj)).mpr ((h4 j (balanced_subset hj)).mp hj)
  exact (mul_eq_zero.mp h6).resolve_left hl.ne'

lemma left_continuous [Nonempty ι] (ht : ∀ j, 0 < t j) : Continuous (left y t s) := by
  have h1 : Continuous (allTime t s) := by unfold allTime onClock dotProduct; fun_prop
  exact (expSum_continuous _ _ _).sub (continuous_const.div h1 fun g => (allTime_pos ht g).ne')

/-- **Theorem 8 (c)** of degradation_joint.rst. Where `G` is not empty, `A_G` has a least value `a`, and there is a best answer if
and only if `S ≤ a` on some clock. (It is so in the case (b) as well, where every increment that is not 0 is in `G`.) -/
theorem wiener_best_iff [Nonempty ι] (ht : ∀ j, 0 < t j) (hz : Spans z) (hS : ∀ g, 0 < left y t (centred z) g)
    (_hG : ∃ j, Balanced y (centred z) j) :
    ∃ a, IsLeast (range (squares (balanced y (centred z)) y t (centred z))) a ∧
      ((∃ mu v g, IsWienerBest y t z mu v g) ↔ ∃ g, left y t (centred z) g ≤ a) := by
  obtain ⟨g₀, hg₀⟩ := balanced_least ht y (centred z)
  refine ⟨_, ⟨⟨g₀, rfl⟩, by rintro _ ⟨g, rfl⟩; exact hg₀ g⟩, ?_⟩
  set a := squares (balanced y (centred z)) y t (centred z) g₀ with ha
  rw [wiener_best_iff_least ht hS]
  have hcont := left_continuous (y := y) (s := centred z) ht
  constructor
  · -- the least value of `S` is no more than what it comes down to along `d`
    rintro ⟨g, hg⟩
    refine ⟨g, ?_⟩
    obtain ⟨d, h1, -, -, -, -, h2⟩ := exists_way y (centred z)
    refine ge_of_tendsto (squares_along h1 h2 g₀) (Eventually.of_forall fun x => (hg (g₀ + x • d)).trans ?_)
    exact sub_le_self _ (div_nonneg (sq_nonneg _) (allTime_nonneg ht _))
  · rintro ⟨g₁, hg₁⟩
    by_cases hall : ∀ g, a ≤ left y t (centred z) g
    · exact ⟨g₁, fun g => hg₁.trans (hall g)⟩
    push Not at hall
    obtain ⟨g₂, hg₂⟩ := hall
    -- far out `S` is above its value at `g₂`
    have hT := clock_runs_off ht (centred_sum z) (hz.centred)
    have hfar : ∀ᶠ g in cocompact (Fin q → ℝ), left y t (centred z) g₂ ≤ left y t (centred z) g := by
      have h1 : Tendsto (fun g => total y ^ 2 / allTime t (centred z) g) (cocompact (Fin q → ℝ)) (𝓝 0) :=
        tendsto_const_nhds.div_atTop hT
      filter_upwards [h1.eventually_lt_const (sub_pos.mpr hg₂)] with g hg
      have h2 : a ≤ squares Finset.univ y t (centred z) g := by
        rw [squares_moved]
        refine (hg₀ g).trans (Finset.sum_le_sum_of_subset_of_nonneg balanced_subset fun j hj _ => ?_)
        exact (mul_pos (coef_pos ht hj) (exp_pos _)).le
      simp only [left] at hg₂ hg ⊢
      linarith
    exact hcont.exists_forall_le' g₂ hfar

/-- **Theorem 8 (b)** of degradation_joint.rst. If every increment that is not 0 is in `G`, and their sum is above 0, there
is a best answer. -/
theorem wiener_best_if_balanced [Nonempty ι] (ht : ∀ j, 0 < t j) (hz : Spans z) (hY : 0 < total y)
    (hS : ∀ g, 0 < left y t (centred z) g) (hG : ∀ j, y j ≠ 0 → Balanced y (centred z) j) :
    ∃ mu v g, IsWienerBest y t z mu v g := by
  have hne : ∃ j, Balanced y (centred z) j := by
    by_contra h
    push Not at h
    have : total y = 0 := Finset.sum_eq_zero fun j _ => by_contra fun hj => h j (hG j hj)
    exact hY.ne' this
  obtain ⟨a, ⟨⟨g₀, rfl⟩, ha⟩, h⟩ := wiener_best_iff ht hz hS hne
  refine h.mpr ⟨g₀, ?_⟩
  have h1 : balanced y (centred z) = moved y :=
    Finset.Subset.antisymm balanced_subset fun j hj => mem_balanced.mpr (hG j (mem_moved.mp hj))
  rw [h1, ← squares_moved]
  exact sub_le_self _ (div_nonneg (sq_nonneg _) (allTime_nonneg ht _))

/-- The remark in Theorem 8: `S = 0` on a clock says that every increment is there the same multiple of its time. -/
theorem left_zero_iff [Nonempty ι] (ht : ∀ j, 0 < t j) (g : Fin q → ℝ) :
    left y t s g = 0 ↔ ∀ j, y j = total y / allTime t s g * onClock t s g j := by
  rw [left_eq ht, Finset.sum_eq_zero_iff_of_nonneg fun j _ => div_nonneg (sq_nonneg _) (onClock_pos ht g j).le]
  constructor
  · intro h j
    have := (div_eq_zero_iff.mp (h j (Finset.mem_univ j))).resolve_right (onClock_pos ht g j).ne'
    exact sub_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp this)
  · intro h j _
    rw [← h j, sub_self]; simp

/-- The remark in Theorem 8: without an increment of 0 every increment is in `G`. -/
theorem balanced_of_no_zero (h : ∀ j, y j ≠ 0) (j : ι) : Balanced y (centred z) j := by
  have h1 : moved y = Finset.univ := Finset.eq_univ_of_forall fun j => mem_moved.mpr (h j)
  exact ⟨mem_moved.mpr (h j), fun _ => 1, fun _ _ => zero_le_one, by simpa [h1] using centred_sum z, one_pos⟩

end Surpyval.DegradationWienerExists

#print axioms Surpyval.DegradationWienerExists.wiener_none_if_exact
#print axioms Surpyval.DegradationWienerExists.balanced_empty_iff
#print axioms Surpyval.DegradationWienerExists.wiener_none_if_unbalanced
#print axioms Surpyval.DegradationWienerExists.wiener_best_iff
#print axioms Surpyval.DegradationWienerExists.wiener_best_if_balanced
