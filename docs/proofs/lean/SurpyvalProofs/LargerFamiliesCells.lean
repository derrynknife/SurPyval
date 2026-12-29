import SurpyvalProofs.LargerFamiliesShapes

/-!
Lemma 3 of larger_families.rst for the best log-likelihood at each shape, `Λ`: what has to be known at a few shapes for no member with a shape
in a cell to be above a number `B`. And Lemma 2 for a function that is concave on a part of the plane only.
-/

open Real Set Filter Topology
open scoped RealInnerProductSpace
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesShapes Surpyval.LargerFamiliesCeilings

namespace Surpyval.LargerFamiliesCells

/-! ## The best at each shape -/

variable {W : ℝ × ℝ × ℝ → ℝ} {C : ℝ → ℝ} {N : ℝ}

/-- `Λ(s)`, the highest value over the members with the shape `s`. -/
noncomputable def top (W : ℝ × ℝ × ℝ → ℝ) (s : ℝ) : ℝ := sSup (W '' {z | z ∈ Params ∧ z.1 = s})

/-- It is a number at every shape. -/
def TopBdd (W : ℝ × ℝ × ℝ → ℝ) : Prop := ∀ s, 0 < s → BddAbove (W '' {z | z ∈ Params ∧ z.1 = s})

lemma le_top (hb : TopBdd W) {z : ℝ × ℝ × ℝ} (hz : z ∈ Params) : W z ≤ top W z.1 := le_csSup (hb _ hz.1) ⟨z, ⟨hz, rfl⟩, rfl⟩

lemma top_le {s B : ℝ} (hs : 0 < s) (h : ∀ z ∈ Params, z.1 = s → W z ≤ B) : top W s ≤ B :=
  csSup_le ⟨_, (s, 1, 0), ⟨⟨hs, one_pos⟩, rfl⟩, rfl⟩ (by rintro _ ⟨z, ⟨hz, he⟩, rfl⟩; exact h z hz he)

/-- `Λ - N C` is concave in the shape if the log-likelihood less `N C` is so in the shape, the spread and the place. -/
theorem top_concave (hc : ConcaveOn ℝ Params (Rest W C N)) (hb : TopBdd W) : ConcaveOn ℝ (Ioi 0) fun s => top W s - N * C s := by
  refine concaveOn_iff_forall_pos.2 ⟨convex_Ioi 0, fun x hx y hy a b ha hb' hab => ?_⟩
  have hx : 0 < x := hx
  have hy : 0 < y := hy
  have hq : 0 < a * x + b * y := by positivity
  simp only [smul_eq_mul]
  set Z := top W (a * x + b * y) - N * C (a * x + b * y) with hZ
  have key : ∀ z ∈ Params, z.1 = x → ∀ u ∈ Params, u.1 = y → a * (W z - N * C x) + b * (W u - N * C y) ≤ Z := by
    rintro z hz rfl u hu rfl
    have h := hc.2 hz hu ha.le hb'.le hab
    have hm : a • z + b • u ∈ Params := hc.1 hz hu ha.le hb'.le hab
    have h1 : (a • z + b • u).1 = a * z.1 + b * u.1 := rfl
    have h2 := le_top hb hm
    simp only [Rest, smul_eq_mul, h1] at h
    rw [h1] at h2
    linarith
  have h1 : ∀ u ∈ Params, u.1 = y → top W x ≤ (Z - b * (W u - N * C y)) / a + N * C x := fun u hu he =>
    top_le hx fun z hz hz1 => by
      have := key z hz hz1 u hu he
      rw [← sub_le_iff_le_add, le_div_iff₀ ha]; linarith
  have h2 : top W y ≤ (Z - a * (top W x - N * C x)) / b + N * C y := top_le hy fun u hu he => by
    have := h1 u hu he
    rw [← sub_le_iff_le_add, le_div_iff₀ ha] at this
    rw [← sub_le_iff_le_add, le_div_iff₀ hb']; linarith
  rw [← sub_le_iff_le_add, le_div_iff₀ hb'] at h2
  linarith

/-! ## Cells -/

/-- The lower of two lines and `C`. -/
noncomputable def roof (C : ℝ → ℝ) (p Lp q Uq r Ur s Ls x : ℝ) : ℝ := C x + min (line p Lp q Uq x) (line r Ur s Ls x)

/-- What is to be known for a cell `[k₁, k₂]`, with `Λ = C + F`: values that `F` has or more at `p` and `s`, and has at most at `q` and `r`,
`p < q ≤ k₁` and `k₂ ≤ r < s`; and that `C` plus the lower of the two lines is at most `B` at both ends and where the lines cross. -/
def CellBelow (S : Set ℝ) (C F : ℝ → ℝ) (B k₁ k₂ : ℝ) : Prop :=
  ∃ p q r s Lp Uq Ur Ls, p ∈ S ∧ s ∈ S ∧ p < q ∧ q ≤ k₁ ∧ k₂ ≤ r ∧ r < s ∧ Lp ≤ F p ∧ F q ≤ Uq ∧ F r ≤ Ur ∧ Ls ≤ F s ∧
    roof C p Lp q Uq r Ur s Ls k₁ ≤ B ∧ roof C p Lp q Uq r Ur s Ls k₂ ≤ B ∧
    ∀ x ∈ Icc k₁ k₂, line p Lp q Uq x = line r Ur s Ls x → roof C p Lp q Uq r Ur s Ls x ≤ B

/-- The same with the line from the left only. -/
def CellAfter (S : Set ℝ) (C F : ℝ → ℝ) (B k₁ k₂ : ℝ) : Prop :=
  ∃ p q Lp Uq, p ∈ S ∧ p < q ∧ q ≤ k₁ ∧ Lp ≤ F p ∧ F q ≤ Uq ∧ C k₁ + line p Lp q Uq k₁ ≤ B ∧ C k₂ + line p Lp q Uq k₂ ≤ B

/-- The same with the line from the right only. -/
def CellBefore (S : Set ℝ) (C F : ℝ → ℝ) (B k₁ k₂ : ℝ) : Prop :=
  ∃ r s Ur Ls, s ∈ S ∧ k₂ ≤ r ∧ r < s ∧ F r ≤ Ur ∧ Ls ≤ F s ∧ C k₁ + line r Ur s Ls k₁ ≤ B ∧ C k₂ + line r Ur s Ls k₂ ≤ B

/-- And with that line for all shapes above 0 up to `k₂`, where `C` is 0 at 0: the line itself is to be at most `B` there. -/
def CellBelow0 (C F : ℝ → ℝ) (B k₂ : ℝ) : Prop :=
  ∃ r s Ur Ls, k₂ ≤ r ∧ r < s ∧ F r ≤ Ur ∧ Ls ≤ F s ∧ C k₂ + line r Ur s Ls k₂ ≤ B ∧ line r Ur s Ls 0 ≤ B

lemma line_mono_right {p Lp q Uq Lp' Uq' x : ℝ} (hpq : p < q) (hx : q ≤ x) (hL : Lp ≤ Lp') (hU : Uq' ≤ Uq) :
    line p Lp' q Uq' x ≤ line p Lp q Uq x := by
  have hd : 0 < q - p := by linarith
  have e : ∀ y z : ℝ, line p y q z x = (z * (x - p) - y * (x - q)) / (q - p) := fun y z => by simp only [line]; field_simp; ring
  rw [e, e]
  refine div_le_div_of_nonneg_right ?_ hd.le
  have := mul_le_mul_of_nonneg_right hL (show 0 ≤ x - q by linarith)
  have := mul_le_mul_of_nonneg_right hU (show 0 ≤ x - p by linarith)
  linarith

lemma line_mono_left {r Ur s Ls Ur' Ls' x : ℝ} (hrs : r < s) (hx : x ≤ r) (hL : Ls ≤ Ls') (hU : Ur' ≤ Ur) :
    line r Ur' s Ls' x ≤ line r Ur s Ls x := by
  have hd : 0 < s - r := by linarith
  have e : ∀ y z : ℝ, line r y s z x = (y * (s - x) - z * (r - x)) / (s - r) := fun y z => by simp only [line]; field_simp; ring
  rw [e, e]
  refine div_le_div_of_nonneg_right ?_ hd.le
  have := mul_le_mul_of_nonneg_right hL (show 0 ≤ r - x by linarith)
  have := mul_le_mul_of_nonneg_right hU (show 0 ≤ s - x by linarith)
  linarith

/-- **Lemma 3** of larger_families.rst for a cell: `Λ = C + F` is at most `B` in it. -/
theorem families_cell_below {S : Set ℝ} {C F : ℝ → ℝ} (hF : ConcaveOn ℝ S F) {B k₁ k₂ : ℝ} (hC : ConvexOn ℝ (Icc k₁ k₂) C)
    (hc : CellBelow S C F B k₁ k₂) {k : ℝ} (hk : k ∈ Icc k₁ k₂) : C k + F k ≤ B := by
  obtain ⟨p, q, r, s, Lp, Uq, Ur, Ls, hp, hs, hpq, hq, hr, hrs, h1, h2, h3, h4, e1, e2, e3⟩ := hc
  have hkS : k ∈ S := hF.1.ordConnected.out hp hs ⟨(hpq.le.trans hq).trans hk.1, hk.2.trans (hr.trans hrs.le)⟩
  have a := families_between_shapes hF (L := fun k => C k + F k) (fun _ _ => rfl) hp hs hkS hpq hq hr hrs hk.1 hk.2
  have b : C k + F k ≤ roof C p Lp q Uq r Ur s Ls k := a.trans (add_le_add_right (min_le_min (line_mono_right hpq (hq.trans hk.1) h1 h2)
    (line_mono_left hrs (hk.2.trans hr) h4 h3)) _)
  refine b.trans ?_
  rcases families_highest_of_lines hC p Lp q Uq r Ur s Ls hk with h | ⟨z, hz, he, h⟩
  · exact h.trans (max_le e1 e2)
  · exact h.trans (max_le (max_le e1 e2) (e3 z hz he))

theorem families_cell_after {S : Set ℝ} {C F : ℝ → ℝ} (hF : ConcaveOn ℝ S F) {B k₁ k₂ : ℝ} (hC : ConvexOn ℝ (Icc k₁ k₂) C)
    (hc : CellAfter S C F B k₁ k₂) {k : ℝ} (hk : k ∈ Icc k₁ k₂) (hkS : k ∈ S) : C k + F k ≤ B := by
  obtain ⟨p, q, Lp, Uq, hp, hpq, hq, h1, h2, e1, e2⟩ := hc
  have a : F k ≤ line p Lp q Uq k := (below_line_right hF hp hkS hpq (hq.trans hk.1)).trans (line_mono_right hpq (hq.trans hk.1) h1 h2)
  have hle := hk.1.trans hk.2
  have := (convex_add_line hC p Lp q Uq).le_max_of_mem_Icc (left_mem_Icc.2 hle) (right_mem_Icc.2 hle) hk
  exact (show C k + F k ≤ C k + line p Lp q Uq k by linarith).trans (this.trans (max_le e1 e2))

theorem families_cell_before {S : Set ℝ} {C F : ℝ → ℝ} (hF : ConcaveOn ℝ S F) {B k₁ k₂ : ℝ} (hC : ConvexOn ℝ (Icc k₁ k₂) C)
    (hc : CellBefore S C F B k₁ k₂) {k : ℝ} (hk : k ∈ Icc k₁ k₂) (hkS : k ∈ S) : C k + F k ≤ B := by
  obtain ⟨r, s, Ur, Ls, hs, hr, hrs, h3, h4, e1, e2⟩ := hc
  have a : F k ≤ line r Ur s Ls k := (below_line_left hF hs hkS hrs (hk.2.trans hr)).trans (line_mono_left hrs (hk.2.trans hr) h4 h3)
  have hle := hk.1.trans hk.2
  have := (convex_add_line hC r Ur s Ls).le_max_of_mem_Icc (left_mem_Icc.2 hle) (right_mem_Icc.2 hle) hk
  exact (show C k + F k ≤ C k + line r Ur s Ls k by linarith).trans (this.trans (max_le e1 e2))

/-- And down to the shape 0. -/
theorem families_cell_below_zero {C F : ℝ → ℝ} (hF : ConcaveOn ℝ (Ioi 0) F) {B k₂ : ℝ} (hC : ConvexOn ℝ (Ioc 0 k₂) C)
    (hC0 : Tendsto C (𝓝[>] 0) (𝓝 0)) (hc : CellBelow0 C F B k₂) {k : ℝ} (hk0 : 0 < k) (hk : k ≤ k₂) : C k + F k ≤ B := by
  obtain ⟨r, s, Ur, Ls, hr, hrs, h3, h4, e2, e0⟩ := hc
  have hs : 0 < s := hk0.trans_le (hk.trans (hr.trans hrs.le))
  have a : F k ≤ line r Ur s Ls k := (below_line_left hF (mem_Ioi.2 hs) (mem_Ioi.2 hk0) hrs (hk.trans hr)).trans
    (line_mono_left hrs (hk.trans hr) h4 h3)
  refine (show C k + F k ≤ C k + line r Ur s Ls k by linarith).trans ?_
  have hl : Tendsto (fun x => C x + line r Ur s Ls x) (𝓝[>] 0) (𝓝 (0 + line r Ur s Ls 0)) :=
    hC0.add ((show Continuous (line r Ur s Ls) by unfold line; fun_prop).tendsto 0 |>.mono_left nhdsWithin_le_nhds)
  rw [zero_add] at hl
  have hm : Tendsto (fun x => max (C x + line r Ur s Ls x) (C k₂ + line r Ur s Ls k₂)) (𝓝[>] 0)
      (𝓝 (max (line r Ur s Ls 0) (C k₂ + line r Ur s Ls k₂))) := hl.max tendsto_const_nhds
  refine (ge_of_tendsto hm ?_).trans (max_le e0 e2)
  filter_upwards [Ioo_mem_nhdsGT hk0] with x hx
  exact (convex_add_line hC r Ur s Ls).le_max_of_mem_Icc ⟨hx.1, hx.2.le.trans hk⟩ ⟨hk0.trans_le hk, le_rfl⟩ ⟨hx.2.le, hk⟩

/-! ## Lemma 2 on a part of the plane -/

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A function that is concave on a convex set is there below its tangent plane. -/
lemma below_tangent_on {l : E → ℝ} {S : Set E} (hl : ConcaveOn ℝ S l) {p g x : E} (hp : p ∈ S) (hx : x ∈ S)
    (hg : HasFDerivAt l (innerSL ℝ g) p) : l x ≤ l p + ⟪g, x - p⟫ := by
  have hline : ConvexOn ℝ (Icc (0 : ℝ) 1) fun t : ℝ => -l (p + t • (x - p)) := by
    have hmem : ∀ t ∈ Icc (0 : ℝ) 1, p + t • (x - p) ∈ S := fun t ht => by
      have := hl.1 hp hx (sub_nonneg.2 ht.2) ht.1 (by ring)
      have e : (1 - t) • p + t • x = p + t • (x - p) := by module
      rwa [e] at this
    refine ⟨convex_Icc 0 1, fun s hs t ht a b ha hb hab => ?_⟩
    have h := hl.2 (hmem s hs) (hmem t ht) ha hb hab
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
  have h := hline.le_slope_of_hasDerivAt (left_mem_Icc.2 zero_le_one) (right_mem_Icc.2 zero_le_one) one_pos hd
  simp only [slope, sub_zero, inv_one, one_smul, zero_smul, add_zero, vsub_eq_sub] at h
  have e : p + (x - p) = x := by abel
  rw [e] at h
  linarith

/-- **Lemma 2** of larger_families.rst for a function that is concave on a convex part `S` of the plane that holds the three points: in the
half plane `ρ > 0` a log-likelihood is, and one with bounds in place of the density where they are log-concave. -/
theorem families_three_points_on {l : EuclideanSpace ℝ (Fin 2) → ℝ} {S : Set (EuclideanSpace ℝ (Fin 2))} (hl : ConcaveOn ℝ S l)
    (T : EuclideanSpace ℝ (Fin 2) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin 2)) {e : Fin 3 → EuclideanSpace ℝ (Fin 2)} {r η : ℝ}
    (hr : 0 ≤ r) (hη : η ≤ 1 / 2) (hS : ∀ j, r • T (third j) ∈ S) (he : ∀ j, ‖e j‖ ≤ η * r)
    (hg : ∀ j, HasFDerivAt l (innerSL ℝ (-(r • T (third j)) + e j)) (r • T (third j)))
    {x : EuclideanSpace ℝ (Fin 2)} (hx : x ∈ S) : ∃ j, l x ≤ l (r • T (third j)) + r ^ 2 * (1 + η) := by
  obtain ⟨j, hj⟩ : ∃ j, ‖x‖ / 2 ≤ ⟪T (third j), x⟫ := by
    obtain ⟨j, hj⟩ := third_cover (T.symm x)
    refine ⟨j, ?_⟩
    rwa [T.symm.norm_map, ← T.inner_map_map, T.apply_symm_apply] at hj
  refine ⟨j, (below_tangent_on hl (hS j) hx (hg j)).trans ?_⟩
  have hv : ‖T (third j)‖ = 1 := by rw [T.norm_map, third_norm]
  set v := T (third j)
  have h1 : ⟪e j, x⟫ ≤ η * r * ‖x‖ :=
    (real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right (he j) (norm_nonneg _))
  have h2 : -⟪e j, v⟫ ≤ η * r := by
    have := abs_real_inner_le_norm (e j) v
    rw [hv, mul_one] at this
    linarith [neg_abs_le ⟪e j, v⟫, he j]
  have h3 : ⟪v, v⟫ = 1 := by rw [real_inner_self_eq_norm_sq, hv]; norm_num
  simp only [inner_add_left, inner_neg_left, inner_sub_right, real_inner_smul_left, real_inner_smul_right, h3]
  have h4 : 0 ≤ r * (⟪v, x⟫ - ‖x‖ / 2) := mul_nonneg hr (by linarith)
  have h5 : 0 ≤ (1 / 2 - η) * (r * ‖x‖) := mul_nonneg (by linarith) (mul_nonneg hr (norm_nonneg _))
  have h6 : 0 ≤ r * (η * r + ⟪e j, v⟫) := mul_nonneg hr (by linarith)
  nlinarith

/-- And in the spread and the place themselves, `(ρ, a)`, which are an affine map `A` of the plane of Lemma 2 (moved to the top and
stretched): three points at which the slopes are as they should be bound the function on all of `S`. -/
theorem families_three_points_of {l : ℝ × ℝ → ℝ} {S : Set (ℝ × ℝ)} (hl : ConcaveOn ℝ S l) (A : EuclideanSpace ℝ (Fin 2) ≃ᵃ[ℝ] ℝ × ℝ)
    {e : Fin 3 → EuclideanSpace ℝ (Fin 2)} {r η : ℝ} (hr : 0 ≤ r) (hη : η ≤ 1 / 2) (hS : ∀ j, A (r • third j) ∈ S)
    (he : ∀ j, ‖e j‖ ≤ η * r) (hg : ∀ j, HasFDerivAt (fun x => l (A x)) (innerSL ℝ (-(r • third j) + e j)) (r • third j))
    {p : ℝ × ℝ} (hp : p ∈ S) : ∃ j, l p ≤ l (A (r • third j)) + r ^ 2 * (1 + η) := by
  have hc : ConcaveOn ℝ (A ⁻¹' S) fun x => l (A x) := hl.comp_affineMap A.toAffineMap
  obtain ⟨j, hj⟩ := families_three_points_on hc (LinearIsometryEquiv.refl ℝ _) hr hη (fun j => hS j) he hg
    (x := A.symm p) (show A (A.symm p) ∈ S by rw [A.apply_symm_apply]; exact hp)
  have hj : l (A (A.symm p)) ≤ l (A (r • third j)) + r ^ 2 * (1 + η) := hj
  rw [A.apply_symm_apply] at hj
  exact ⟨j, hj⟩

end Surpyval.LargerFamiliesCells

#print axioms Surpyval.LargerFamiliesCells.top_concave
#print axioms Surpyval.LargerFamiliesCells.families_cell_below
#print axioms Surpyval.LargerFamiliesCells.families_cell_after
#print axioms Surpyval.LargerFamiliesCells.families_cell_before
#print axioms Surpyval.LargerFamiliesCells.families_cell_below_zero
#print axioms Surpyval.LargerFamiliesCells.families_three_points_on
#print axioms Surpyval.LargerFamiliesCells.families_three_points_of
