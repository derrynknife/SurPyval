import Mathlib

/-!
Two ceilings of larger_families.rst that need nothing of a family: Lemma 2 bounds a concave function in the
plane from three points about its top, and Lemma 3 one of one shape between two shapes.
-/

open Real Set
open scoped RealInnerProductSpace

namespace Surpyval.LargerFamiliesCeilings

/-! ## Lemma 2 -/

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A concave function is below its tangent plane. -/
lemma below_tangent {l : E → ℝ} (hl : ConcaveOn ℝ univ l) {p g : E}
    (hg : HasFDerivAt l (innerSL ℝ g) p) (x : E) : l x ≤ l p + ⟪g, x - p⟫ := by
  have hline : ConvexOn ℝ univ fun t : ℝ => -l (p + t • (x - p)) := by
    refine ⟨convex_univ, fun s _ t _ a b ha hb hab => ?_⟩
    have h := hl.2 (mem_univ (p + s • (x - p))) (mem_univ (p + t • (x - p))) ha hb hab
    have e : a • (p + s • (x - p)) + b • (p + t • (x - p)) = p + (a • s + b • t) • (x - p) := by
      obtain rfl : a = 1 - b := by linarith
      simp only [smul_eq_mul]
      module
    rw [e] at h
    simp only [smul_eq_mul] at h ⊢
    linarith
  have hd : HasDerivAt (fun t : ℝ => -l (p + t • (x - p))) (-⟪g, x - p⟫) 0 := by
    have h1 : HasDerivAt (fun t : ℝ => p + t • (x - p)) (x - p) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (x - p)).const_add p
    have h2 : HasFDerivAt l (innerSL ℝ g) (p + (0 : ℝ) • (x - p)) := by rw [zero_smul, add_zero]; exact hg
    have h3 : HasDerivAt (fun t : ℝ => l (p + t • (x - p))) (innerSL ℝ g (x - p)) 0 :=
      HasFDerivAt.comp_hasDerivAt (0 : ℝ) h2 h1
    rw [innerSL_apply_apply] at h3
    exact h3.neg
  have h := hline.le_slope_of_hasDerivAt (mem_univ 0) (mem_univ 1) one_pos hd
  simp only [slope, sub_zero, inv_one, one_smul, zero_smul, add_zero, vsub_eq_sub] at h
  have e : p + (x - p) = x := by abel
  rw [e] at h
  linarith

/-- **Lemma 2** of larger_families.rst, for any directions `v j` of length 1 one of which is within 60 degrees of
every direction. If the slope of a concave `l` at `r • v j` is `-r • v j + e j` with `e j` no longer than `η r`, `η ≤ 1/2`,
then `l` is nowhere above the highest of its values there by more than `r² (1 + η)`. -/
theorem families_ceiling_of_directions {ι : Type*} {l : E → ℝ} (hl : ConcaveOn ℝ univ l) {v e : ι → E} {r η : ℝ}
    (hr : 0 ≤ r) (hη : η ≤ 1 / 2) (hv : ∀ j, ‖v j‖ = 1) (hcover : ∀ u : E, ∃ j, ‖u‖ / 2 ≤ ⟪v j, u⟫)
    (he : ∀ j, ‖e j‖ ≤ η * r) (hg : ∀ j, HasFDerivAt l (innerSL ℝ (-(r • v j) + e j)) (r • v j)) (x : E) :
    ∃ j, l x ≤ l (r • v j) + r ^ 2 * (1 + η) := by
  obtain ⟨j, hj⟩ := hcover x
  refine ⟨j, (below_tangent hl (hg j) x).trans ?_⟩
  have h1 : ⟪e j, x⟫ ≤ η * r * ‖x‖ :=
    (real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right (he j) (norm_nonneg _))
  have h2 : -⟪e j, v j⟫ ≤ η * r := by
    have := abs_real_inner_le_norm (e j) (v j)
    rw [hv j, mul_one] at this
    linarith [neg_abs_le ⟪e j, v j⟫, he j]
  have h3 : ⟪v j, v j⟫ = 1 := by rw [real_inner_self_eq_norm_sq, hv j]; norm_num
  simp only [inner_add_left, inner_neg_left, inner_sub_right, real_inner_smul_left, real_inner_smul_right, h3]
  have h4 : 0 ≤ r * (⟪v j, x⟫ - ‖x‖ / 2) := mul_nonneg hr (by linarith)
  have h5 : 0 ≤ (1 / 2 - η) * (r * ‖x‖) := mul_nonneg (by linarith) (mul_nonneg hr (norm_nonneg _))
  have h6 : 0 ≤ r * (η * r + ⟪e j, v j⟫) := mul_nonneg hr (by linarith)
  nlinarith

/-- Three directions 120 degrees apart. -/
noncomputable def third (j : Fin 3) : EuclideanSpace ℝ (Fin 2) :=
  !₂[![1, -1 / 2, -1 / 2] j, ![0, √3 / 2, -(√3 / 2)] j]

lemma third_norm (j : Fin 3) : ‖third j‖ = 1 := by
  have h3 : √3 ^ 2 = 3 := sq_sqrt (by norm_num)
  rw [EuclideanSpace.norm_eq, sqrt_eq_one]
  fin_cases j <;> simp [third, Fin.sum_univ_two, div_pow, h3] <;> norm_num

lemma third_cover (u : EuclideanSpace ℝ (Fin 2)) : ∃ j, ‖u‖ / 2 ≤ ⟪third j, u⟫ := by
  have h3 : √3 ^ 2 = 3 := sq_sqrt (by norm_num)
  have h0 : 0 < √3 := sqrt_pos.2 (by norm_num)
  have hn : ‖u‖ ^ 2 = u 0 ^ 2 + u 1 ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq]; simp [Fin.sum_univ_two]
  have hpos := norm_nonneg u
  by_contra! hall
  have a := hall 0
  have b := hall 1
  have c := hall 2
  simp [third, PiLp.inner_apply, Fin.sum_univ_two] at a b c
  -- the last two say that `√3 |u 1| < ‖u‖ + u 0`, and the first that `u 0 < ‖u‖ / 2`
  set n := ‖u‖
  have hb : √3 * u 1 < n + u 0 := by nlinarith
  have hc : -(√3 * u 1) < n + u 0 := by nlinarith
  have hs : (√3 * u 1) ^ 2 < (n + u 0) ^ 2 := sq_lt_sq' (by linarith) hb
  rw [mul_pow, h3] at hs
  have hp : 0 < n + u 0 := by linarith
  nlinarith

/-- **Lemma 2** of larger_families.rst. With `v 0`, `v 1`, `v 2` 120 degrees apart in the plane: if the slope of a concave
`l` at `r • v j` is `-r • v j + e j` with `e j` no longer than `η r`, `η ≤ 1/2`, then `l` is nowhere above the highest of
the three values by more than `r² (1 + η)`. (Any three such directions are these after a turn of the plane, which `T` is.) -/
theorem families_three_points {l : EuclideanSpace ℝ (Fin 2) → ℝ} (hl : ConcaveOn ℝ univ l)
    (T : EuclideanSpace ℝ (Fin 2) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin 2)) {e : Fin 3 → EuclideanSpace ℝ (Fin 2)} {r η : ℝ}
    (hr : 0 ≤ r) (hη : η ≤ 1 / 2) (he : ∀ j, ‖e j‖ ≤ η * r)
    (hg : ∀ j, HasFDerivAt l (innerSL ℝ (-(r • T (third j)) + e j)) (r • T (third j))) (x : EuclideanSpace ℝ (Fin 2)) :
    l x ≤ (Finset.univ.sup' Finset.univ_nonempty fun j => l (r • T (third j))) + r ^ 2 * (1 + η) := by
  have hcover : ∀ u, ∃ j, ‖u‖ / 2 ≤ ⟪T (third j), u⟫ := fun u => by
    obtain ⟨j, hj⟩ := third_cover (T.symm u)
    refine ⟨j, ?_⟩
    rwa [T.symm.norm_map, ← T.inner_map_map, T.apply_symm_apply] at hj
  obtain ⟨j, hj⟩ := families_ceiling_of_directions hl (v := fun j => T (third j)) hr hη
    (fun j => by rw [T.norm_map, third_norm]) hcover he hg x
  exact hj.trans (add_le_add_left (Finset.le_sup' (fun j => l (r • T (third j))) (Finset.mem_univ j)) _)

/-! ## Lemma 3 -/

/-- The line through `(p, y)` and `(q, z)`. -/
noncomputable def line (p y q z x : ℝ) : ℝ := y + (z - y) / (q - p) * (x - p)

/-- Outside a chord, to the right, a concave function is below the chord's line. -/
lemma below_line_right {S : Set ℝ} {f : ℝ → ℝ} (hf : ConcaveOn ℝ S f) {p q x : ℝ} (hp : p ∈ S) (hx : x ∈ S)
    (hpq : p < q) (hqx : q ≤ x) : f x ≤ line p (f p) q (f q) x := by
  rcases hqx.eq_or_lt with rfl | hqx
  · have : q - p ≠ 0 := by linarith
    simp only [line]; field_simp; linarith
  have h := hf.slope_anti_adjacent hp hx hpq hqx
  rw [div_le_iff₀ (by linarith)] at h
  have e : line p (f p) q (f q) x = f q + (f q - f p) / (q - p) * (x - q) := by
    have : q - p ≠ 0 := by linarith
    simp only [line]; field_simp; ring
  linarith

/-- The same to the left. -/
lemma below_line_left {S : Set ℝ} {f : ℝ → ℝ} (hf : ConcaveOn ℝ S f) {p q x : ℝ} (hq : q ∈ S) (hx : x ∈ S)
    (hpq : p < q) (hxp : x ≤ p) : f x ≤ line p (f p) q (f q) x := by
  rcases hxp.eq_or_lt with rfl | hxp
  · simp [line]
  have h := hf.slope_anti_adjacent hx hq hxp hpq
  rw [le_div_iff₀ (by linarith)] at h
  simp only [line]
  nlinarith

lemma convex_add_line {S : Set ℝ} {C : ℝ → ℝ} (hC : ConvexOn ℝ S C) (p y q z : ℝ) :
    ConvexOn ℝ S fun x => C x + line p y q z x := by
  refine hC.add ⟨hC.1, fun s _ t _ a b _ _ hab => le_of_eq ?_⟩
  simp only [line, smul_eq_mul]
  have : b = 1 - a := by linarith
  subst this; ring

/-- **Lemma 3** of larger_families.rst, first half. With `Λ = C + Φ` and `Φ` concave, `Λ` is between the shapes `k₁` and `k₂`
at most `C` plus the lower of two lines: that through the values of `Φ` at two shapes up to `k₁`, and that at two from `k₂`
on. -/
theorem families_between_shapes {S : Set ℝ} {L C F : ℝ → ℝ} (hF : ConcaveOn ℝ S F) (hL : ∀ k ∈ S, L k = C k + F k)
    {p q k₁ k₂ r s k : ℝ} (hp : p ∈ S) (hs : s ∈ S) (hk : k ∈ S) (hpq : p < q) (hq : q ≤ k₁)
    (hr : k₂ ≤ r) (hrs : r < s) (h1 : k₁ ≤ k) (h2 : k ≤ k₂) :
    L k ≤ C k + min (line p (F p) q (F q) k) (line r (F r) s (F s) k) := by
  rw [hL k hk]
  exact add_le_add_right (le_min (below_line_right hF hp hk hpq (hq.trans h1))
    (below_line_left hF hs hk hrs (h2.trans hr))) _

/-- **Lemma 3** of larger_families.rst, second half. `C`, convex, plus the lower of two lines is highest at `k₁`, at `k₂` or where
the lines cross: with `c` such a place it is at most the highest of the three values, and where they do not cross between the
two shapes, of the two at the ends. -/
theorem families_highest_of_lines {k₁ k₂ : ℝ} {C : ℝ → ℝ} (hC : ConvexOn ℝ (Icc k₁ k₂) C) (p y q z p' y' q' z' : ℝ)
    {k : ℝ} (hk : k ∈ Icc k₁ k₂) :
    let g := fun x => C x + min (line p y q z x) (line p' y' q' z' x)
    g k ≤ max (g k₁) (g k₂) ∨
      ∃ c ∈ Icc k₁ k₂, line p y q z c = line p' y' q' z' c ∧ g k ≤ max (max (g k₁) (g k₂)) (g c) := by
  intro g
  set A := line p y q z with hA
  set B := line p' y' q' z' with hB
  have hle : k₁ ≤ k₂ := hk.1.trans hk.2
  -- between two places at which the same line is the lower one
  have onA : ∀ a ∈ Icc k₁ k₂, ∀ b ∈ Icc k₁ k₂, a ≤ k → k ≤ b → A a ≤ B a → A b ≤ B b → g k ≤ max (g a) (g b) := by
    intro a ha b hb hak hkb hAa hAb
    have h := (convex_add_line hC p y q z).le_max_of_mem_Icc ha hb ⟨hak, hkb⟩
    rw [show g a = C a + A a from congrArg (C a + ·) (min_eq_left hAa),
      show g b = C b + A b from congrArg (C b + ·) (min_eq_left hAb)]
    exact (add_le_add_right (min_le_left _ _) _).trans h
  have onB : ∀ a ∈ Icc k₁ k₂, ∀ b ∈ Icc k₁ k₂, a ≤ k → k ≤ b → B a ≤ A a → B b ≤ A b → g k ≤ max (g a) (g b) := by
    intro a ha b hb hak hkb hAa hAb
    have h := (convex_add_line hC p' y' q' z').le_max_of_mem_Icc ha hb ⟨hak, hkb⟩
    rw [show g a = C a + B a from congrArg (C a + ·) (min_eq_right hAa),
      show g b = C b + B b from congrArg (C b + ·) (min_eq_right hAb)]
    exact (add_le_add_right (min_le_right _ _) _).trans h
  have h1 : k₁ ∈ Icc k₁ k₂ := left_mem_Icc.2 hle
  have h2 : k₂ ∈ Icc k₁ k₂ := right_mem_Icc.2 hle
  have hcont : ContinuousOn (fun x => A x - B x) (Icc k₁ k₂) := by
    simp only [hA, hB, line]; fun_prop
  rcases le_total (A k₁) (B k₁) with ha | ha <;> rcases le_total (A k₂) (B k₂) with hb | hb
  · exact Or.inl (onA _ h1 _ h2 hk.1 hk.2 ha hb)
  · right
    obtain ⟨c, hc, h0⟩ := intermediate_value_Icc hle hcont (show (0 : ℝ) ∈ Icc _ _ from ⟨by linarith, by linarith⟩)
    have hAB : A c = B c := by simpa [sub_eq_zero] using h0
    refine ⟨c, hc, hAB, ?_⟩
    rcases le_total k c with h | h
    · exact (onA _ h1 _ hc hk.1 h ha hAB.le).trans (max_le_max (le_max_left _ _) le_rfl)
    · exact (onB _ hc _ h2 h hk.2 hAB.ge hb).trans (by
        rw [max_comm]; exact max_le_max (le_max_right _ _) le_rfl)
  · right
    obtain ⟨c, hc, h0⟩ := intermediate_value_Icc' hle hcont (show (0 : ℝ) ∈ Icc _ _ from ⟨by linarith, by linarith⟩)
    have hAB : A c = B c := by simpa [sub_eq_zero] using h0
    refine ⟨c, hc, hAB, ?_⟩
    rcases le_total k c with h | h
    · exact (onB _ h1 _ hc hk.1 h ha hAB.ge).trans (max_le_max (le_max_left _ _) le_rfl)
    · exact (onA _ hc _ h2 h hk.2 hAB.le hb).trans (by
        rw [max_comm]; exact max_le_max (le_max_right _ _) le_rfl)
  · exact Or.inl (onB _ h1 _ h2 hk.1 hk.2 ha hb)

end Surpyval.LargerFamiliesCeilings

#print axioms Surpyval.LargerFamiliesCeilings.families_ceiling_of_directions
#print axioms Surpyval.LargerFamiliesCeilings.families_three_points
#print axioms Surpyval.LargerFamiliesCeilings.families_between_shapes
#print axioms Surpyval.LargerFamiliesCeilings.families_highest_of_lines
