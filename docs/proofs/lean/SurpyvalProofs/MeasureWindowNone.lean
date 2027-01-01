import SurpyvalProofs.MeasureWindowBendsFit

/-!
# Units seen through windows: that there is no best answer, with the package's numbers

Theorem 36c, part 1, of `docs/proofs/other_measures.rst`, for the two-parameter Weibull (the last sentence of Theorem 36, part 3). `none_by_cells` takes it as known that every
member in the part left out of the cover is above a limit law. Here that is proven, for a part `K` around a limit with `h = 0` or `β = 0`, from the slopes at the limit and the
package's bounds of the second derivatives over `K` (Theorem 36b), in the two ways that the package has (`_valley`): `none_from_the_side`, `none_from_the_foot`. The other laws, with
the package's numbers put in, are in `MeasureWindowNoneLaws.lean`.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureWindowNone

open MeasureWindowSquares MeasureWindowCorners MeasureWindowCells MeasureWindowEdges MeasureWindowBendsFit

set_option linter.unusedSectionVars false

variable {ι : Type*} [Fintype ι] {w p a x : ι → ℝ} {b : ι → WithTop ℝ} {A P u₀ u₁ v₀ v₁ A₁ A₂ B h₀ β₀ f : ℝ}

/-- The slope by `β` moves by at most `B` for each unit of `h`. -/
lemma slope_moves (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i)
    (hb : ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc v₀ v₁, |bendHB (squaresAt w p a x b A P) h β| ≤ B) {β h h' : ℝ} (hβ : β ∈ Icc v₀ v₁) (hh : h ∈ Icc u₀ u₁) (hh' : h' ∈ Icc u₀ u₁) :
    |slopeB (squaresAt w p a x b A P) h' β - slopeB (squaresAt w p a x b A P) h β| ≤ B * |h' - h| := by
  have hS := plane_smooth hs hA hP ha
  have hS' := hS.contDiffOn (s := univ)
  set f : ℝ × ℝ → ℝ := fun z => squaresAt w p a x b A P z.1 z.2 with hf
  have D : ∀ t : ℝ, HasDerivAt (fun t => slopeB (squaresAt w p a x b A P) t β) (bendHB (squaresAt w p a x b A P) t β) t := fun t => by
    have e : (fun t => slopeB (squaresAt w p a x b A P) t β) = fun t => fderiv ℝ f (t, β) (0, 1) := funext fun t => (slopes_are isOpen_univ hS' (mem_univ (t, β))).2
    have d := ((hS.contDiffAt.fderiv_right (x₀ := (t, β)) (m := 1) (by norm_num)).differentiableAt one_ne_zero).hasFDerivAt
    have l : HasDerivAt (fun t : ℝ => (t, β)) ((1 : ℝ), (0 : ℝ)) t := (hasDerivAt_id t).prodMk (hasDerivAt_const t β)
    have k := (HasFDerivAt.comp_hasDerivAt (x := t) (f := fun t : ℝ => (t, β)) (l := fderiv ℝ f) d l).clm_apply (hasDerivAt_const t ((0 : ℝ), (1 : ℝ)))
    have sym := (hS.contDiffAt (x := (t, β))).isSymmSndFDerivAt (by simp) ((1 : ℝ), (0 : ℝ)) ((0 : ℝ), (1 : ℝ))
    rw [e, (bends_are isOpen_univ hS' (mem_univ (t, β))).2.1, ← sym]
    exact k.congr_deriv (by simp)
  have k := (convex_Icc u₀ u₁).norm_image_sub_le_of_norm_hasDerivWithin_le (f := fun t => slopeB (squaresAt w p a x b A P) t β) (C := B)
    (fun t ht => (D t).hasDerivWithinAt) (fun t ht => by rw [Real.norm_eq_abs]; exact hb t ht β hβ) hh hh'
  simpa [Real.norm_eq_abs] using k

/-- The slope by `h` moves by at most `B` for each unit of `β`. -/
lemma slope_moves' (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i)
    (hb : ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc v₀ v₁, |bendHB (squaresAt w p a x b A P) h β| ≤ B) {h β β' : ℝ} (hh : h ∈ Icc u₀ u₁) (hβ : β ∈ Icc v₀ v₁) (hβ' : β' ∈ Icc v₀ v₁) :
    |slopeH (squaresAt w p a x b A P) h β' - slopeH (squaresAt w p a x b A P) h β| ≤ B * |β' - β| := by
  have hS := plane_smooth hs hA hP ha
  have hS' := hS.contDiffOn (s := univ)
  set f : ℝ × ℝ → ℝ := fun z => squaresAt w p a x b A P z.1 z.2 with hf
  have D : ∀ t : ℝ, HasDerivAt (fun t => slopeH (squaresAt w p a x b A P) h t) (bendHB (squaresAt w p a x b A P) h t) t := fun t => by
    have e : (fun t => slopeH (squaresAt w p a x b A P) h t) = fun t => fderiv ℝ f (h, t) (1, 0) := funext fun t => (slopes_are isOpen_univ hS' (mem_univ (h, t))).1
    have d := ((hS.contDiffAt.fderiv_right (x₀ := (h, t)) (m := 1) (by norm_num)).differentiableAt one_ne_zero).hasFDerivAt
    have l : HasDerivAt (fun t : ℝ => (h, t)) ((0 : ℝ), (1 : ℝ)) t := (hasDerivAt_const t h).prodMk (hasDerivAt_id t)
    have k := (HasFDerivAt.comp_hasDerivAt (x := t) (f := fun t : ℝ => (h, t)) (l := fderiv ℝ f) d l).clm_apply (hasDerivAt_const t ((1 : ℝ), (0 : ℝ)))
    rw [e, (bends_are isOpen_univ hS' (mem_univ (h, t))).2.1]
    exact k.congr_deriv (by simp [hf])
  have k := (convex_Icc v₀ v₁).norm_image_sub_le_of_norm_hasDerivWithin_le (f := fun t => slopeH (squaresAt w p a x b A P) h t) (C := B)
    (fun t ht => (D t).hasDerivWithinAt) (fun t ht => by rw [Real.norm_eq_abs]; exact hb h hh t ht) hβ hβ'
  simpa [Real.norm_eq_abs] using k

/-- **Every member in `K` is above a limit with `β = 0`**: the one with its own `h`. At one of these limits the slope up, `S_β`, is enough for all of `K`: it is above what the
mixed derivative and a second derivative below 0 can take from it. `s` is how far `K` goes along the side. -/
theorem rises_from_the_foot (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (B0 : 0 ≤ B)
    (hb : ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc 0 v₁, A₁ ≤ bendHH (squaresAt w p a x b A P) h β ∧ A₂ ≤ bendBB (squaresAt w p a x b A P) h β ∧ |bendHB (squaresAt w p a x b A P) h β| ≤ B)
    (hin : h₀ ∈ Icc u₀ u₁) {s : ℝ} (hs' : h₀ - u₀ ≤ s ∧ u₁ - h₀ ≤ s) (up : B * s < slopeB (squaresAt w p a x b A P) h₀ 0 + min A₂ 0 / 2 * v₁) :
    ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc 0 v₁, 0 < β → squaresAt w p a x b A P h 0 < squaresAt w p a x b A P h β := fun h hh β hβ b0 => by
  have v0 : (0 : ℝ) ≤ v₁ := hβ.1.trans hβ.2
  have k := plane_low (plane_smooth hs hA hP ha) ((convex_Icc u₀ u₁).prod (convex_Icc 0 v₁)) (fun z hz => hb z.1 hz.1 z.2 hz.2) (c := (h, 0)) (θ := (h, β))
    ⟨hh, le_rfl, v0⟩ ⟨hh, hβ⟩
  have m := slope_moves (v₀ := 0) (v₁ := v₁) hs hA hP ha (fun h hh β hβ => (hb h hh β hβ).2.2) ⟨le_rfl, v0⟩ hin hh
  have n : B * |h - h₀| ≤ B * s := mul_le_mul_of_nonneg_left (abs_le.mpr ⟨by linarith [hh.1], by linarith [hh.2]⟩) B0
  have o := (abs_le.mp m).1
  simp only [sub_self, mul_zero, zero_add, zero_mul, sub_zero, abs_zero] at k
  have q1 := mul_le_mul_of_nonpos_left hβ.2 (min_le_right A₂ 0)
  have q2 := mul_le_mul_of_nonneg_right (min_le_left A₂ 0) hβ.1
  have q3 : 0 < β * (slopeB (squaresAt w p a x b A P) h 0 + A₂ / 2 * β) := mul_pos b0 (by linarith)
  nlinarith

/-- **The same for the limits with `h = 0`**: the one with the member's own `β`. -/
theorem rises_from_the_side (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (B0 : 0 ≤ B)
    (hb : ∀ h ∈ Icc 0 u₁, ∀ β ∈ Icc v₀ v₁, A₁ ≤ bendHH (squaresAt w p a x b A P) h β ∧ A₂ ≤ bendBB (squaresAt w p a x b A P) h β ∧ |bendHB (squaresAt w p a x b A P) h β| ≤ B)
    (hin : β₀ ∈ Icc v₀ v₁) {s : ℝ} (hs' : β₀ - v₀ ≤ s ∧ v₁ - β₀ ≤ s) (up : B * s < slopeH (squaresAt w p a x b A P) 0 β₀ + min A₁ 0 / 2 * u₁) :
    ∀ β ∈ Icc v₀ v₁, ∀ h ∈ Icc 0 u₁, 0 < h → squaresAt w p a x b A P 0 β < squaresAt w p a x b A P h β := fun β hβ h hh h0 => by
  have v0 : (0 : ℝ) ≤ u₁ := hh.1.trans hh.2
  have k := plane_low (plane_smooth hs hA hP ha) ((convex_Icc 0 u₁).prod (convex_Icc v₀ v₁)) (fun z hz => hb z.1 hz.1 z.2 hz.2) (c := (0, β)) (θ := (h, β))
    ⟨⟨le_rfl, v0⟩, hβ⟩ ⟨hh, hβ⟩
  have m := slope_moves' (u₀ := 0) (u₁ := u₁) hs hA hP ha (fun h hh β hβ => (hb h hh β hβ).2.2) ⟨le_rfl, v0⟩ hin hβ
  have n : B * |β - β₀| ≤ B * s := mul_le_mul_of_nonneg_left (abs_le.mpr ⟨by linarith [hβ.1], by linarith [hβ.2]⟩) B0
  have o := (abs_le.mp m).1
  simp only [sub_self, mul_zero, add_zero, sub_zero, abs_zero] at k
  have q1 := mul_le_mul_of_nonpos_left hh.2 (min_le_right A₁ 0)
  have q2 := mul_le_mul_of_nonneg_right (min_le_left A₁ 0) hh.1
  have q3 : 0 < h * (slopeH (squaresAt w p a x b A P) 0 β + A₁ / 2 * h) := mul_pos h0 (by linarith)
  nlinarith

/-- **Where the slope is enough next to the limit alone**, and the second derivatives show `S` to be convex over `K`. At the bottom of the side the slope along it is 0. Here `m` is
the most that this slope can take off for each unit along the side (its size `|S_h|`, or 0 at a corner from which it goes up), and it is asked to be next to none of the slope up
(`left`). Then every member in `K` is above the limit with its own `h`, or above the one at `h₀`. -/
theorem foot_by_convexity (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (B0 : 0 ≤ B) (p₂ : 0 < A₂) (conv : B ^ 2 ≤ A₁ * A₂)
    (hb : ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc 0 v₁, A₁ ≤ bendHH (squaresAt w p a x b A P) h β ∧ A₂ ≤ bendBB (squaresAt w p a x b A P) h β ∧ |bendHB (squaresAt w p a x b A P) h β| ≤ B)
    (hin : h₀ ∈ Icc u₀ u₁) (g0 : 0 < slopeB (squaresAt w p a x b A P) h₀ 0)
    {m : ℝ} (back : ∀ h ∈ Icc u₀ u₁, -(m * |h - h₀|) ≤ slopeH (squaresAt w p a x b A P) h₀ 0 * (h - h₀))
    (left : B ≠ 0 → 2 * A₂ * m < B * slopeB (squaresAt w p a x b A P) h₀ 0) :
    ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc 0 v₁, 0 < β → squaresAt w p a x b A P h 0 < squaresAt w p a x b A P h β ∨ squaresAt w p a x b A P h₀ 0 < squaresAt w p a x b A P h β :=
    fun h hh β hβ b0 => by
  have v0 : (0 : ℝ) ≤ v₁ := hβ.1.trans hβ.2
  set g := slopeB (squaresAt w p a x b A P) h₀ 0
  set s := slopeH (squaresAt w p a x b A P) h₀ 0
  rcases lt_or_ge (B * |h - h₀|) g with c | c
  · left
    have k := plane_low (plane_smooth hs hA hP ha) ((convex_Icc u₀ u₁).prod (convex_Icc 0 v₁)) (fun z hz => hb z.1 hz.1 z.2 hz.2) (c := (h, 0)) (θ := (h, β))
      ⟨hh, le_rfl, v0⟩ ⟨hh, hβ⟩
    have mv := slope_moves (v₀ := 0) (v₁ := v₁) hs hA hP ha (fun h hh β hβ => (hb h hh β hβ).2.2) ⟨le_rfl, v0⟩ hin hh
    have o := (abs_le.mp mv).1
    simp only [sub_self, mul_zero, zero_add, zero_mul, sub_zero, abs_zero] at k
    have q3 : 0 < β * slopeB (squaresAt w p a x b A P) h 0 := mul_pos b0 (by linarith)
    have q4 : 0 < A₂ * β ^ 2 := by positivity
    nlinarith
  · right
    have k := plane_low (plane_smooth hs hA hP ha) ((convex_Icc u₀ u₁).prod (convex_Icc 0 v₁)) (fun z hz => hb z.1 hz.1 z.2 hz.2) (c := (h₀, 0)) (θ := (h, β))
      ⟨hin, le_rfl, v0⟩ ⟨hh, hβ⟩
    simp only [sub_zero, abs_mul, abs_of_pos b0] at k
    set e := |h - h₀| with he
    have e0 : 0 ≤ e := abs_nonneg _
    have e2 : (h - h₀) ^ 2 = e ^ 2 := by rw [he, sq_abs]
    rw [e2] at k
    have l1 : -(m * e) ≤ s * (h - h₀) := back h hh
    have B1 : 0 < B := by
      rcases B0.eq_or_lt with z | z
      · rw [← z, zero_mul] at c; exact absurd c (not_le.mpr g0)
      · exact z
    have e1 : 0 < e := by
      rcases e0.eq_or_lt with z | z
      · rw [← z, mul_zero] at c; exact absurd c (not_le.mpr g0)
      · exact z
    -- `2 A₂` times what is added
    have main : 0 < 2 * A₂ * (-(m * e) + g * β + 1 / 2 * (A₁ * e ^ 2 + A₂ * β ^ 2 - 2 * B * (e * β))) := by
      have c1 := mul_lt_mul_of_pos_right (left B1.ne') e1
      have c2 := mul_le_mul_of_nonneg_right conv (sq_nonneg e)
      have c3 := sq_nonneg (A₂ * β - (B * e - g))
      have c4 : 0 ≤ (B * e - g) * g := mul_nonneg (sub_nonneg.mpr c) g0.le
      have id : 2 * A₂ * (-(m * e) + g * β + 1 / 2 * (A₁ * e ^ 2 + A₂ * β ^ 2 - 2 * B * (e * β))) =
          (B * g * e - 2 * A₂ * m * e) + (A₁ * A₂ * e ^ 2 - B ^ 2 * e ^ 2) + (A₂ * β - (B * e - g)) ^ 2 + (B * e - g) * g := by ring
      rw [id]; linarith
    have pos := (mul_pos_iff_of_pos_left (by positivity : (0 : ℝ) < 2 * A₂)).mp main
    linarith

/-- The same for the limits with `h = 0`. -/
theorem side_by_convexity (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (B0 : 0 ≤ B) (p₁ : 0 < A₁) (conv : B ^ 2 ≤ A₁ * A₂)
    (hb : ∀ h ∈ Icc 0 u₁, ∀ β ∈ Icc v₀ v₁, A₁ ≤ bendHH (squaresAt w p a x b A P) h β ∧ A₂ ≤ bendBB (squaresAt w p a x b A P) h β ∧ |bendHB (squaresAt w p a x b A P) h β| ≤ B)
    (hin : β₀ ∈ Icc v₀ v₁) (g0 : 0 < slopeH (squaresAt w p a x b A P) 0 β₀)
    {m : ℝ} (back : ∀ β ∈ Icc v₀ v₁, -(m * |β - β₀|) ≤ slopeB (squaresAt w p a x b A P) 0 β₀ * (β - β₀))
    (left : B ≠ 0 → 2 * A₁ * m < B * slopeH (squaresAt w p a x b A P) 0 β₀) :
    ∀ β ∈ Icc v₀ v₁, ∀ h ∈ Icc 0 u₁, 0 < h → squaresAt w p a x b A P 0 β < squaresAt w p a x b A P h β ∨ squaresAt w p a x b A P 0 β₀ < squaresAt w p a x b A P h β :=
    fun β hβ h hh h0 => by
  have v0 : (0 : ℝ) ≤ u₁ := hh.1.trans hh.2
  set g := slopeH (squaresAt w p a x b A P) 0 β₀
  set s := slopeB (squaresAt w p a x b A P) 0 β₀
  rcases lt_or_ge (B * |β - β₀|) g with c | c
  · left
    have k := plane_low (plane_smooth hs hA hP ha) ((convex_Icc 0 u₁).prod (convex_Icc v₀ v₁)) (fun z hz => hb z.1 hz.1 z.2 hz.2) (c := (0, β)) (θ := (h, β))
      ⟨⟨le_rfl, v0⟩, hβ⟩ ⟨hh, hβ⟩
    have mv := slope_moves' (u₀ := 0) (u₁ := u₁) hs hA hP ha (fun h hh β hβ => (hb h hh β hβ).2.2) ⟨le_rfl, v0⟩ hin hβ
    have o := (abs_le.mp mv).1
    simp only [sub_self, mul_zero, add_zero, sub_zero, abs_zero] at k
    have q3 : 0 < h * slopeH (squaresAt w p a x b A P) 0 β := mul_pos h0 (by linarith)
    have q4 : 0 < A₁ * h ^ 2 := by positivity
    nlinarith
  · right
    have k := plane_low (plane_smooth hs hA hP ha) ((convex_Icc 0 u₁).prod (convex_Icc v₀ v₁)) (fun z hz => hb z.1 hz.1 z.2 hz.2) (c := (0, β₀)) (θ := (h, β))
      ⟨⟨le_rfl, v0⟩, hin⟩ ⟨hh, hβ⟩
    simp only [sub_zero, abs_mul, abs_of_pos h0] at k
    set e := |β - β₀| with he
    have e0 : 0 ≤ e := abs_nonneg _
    have e2 : (β - β₀) ^ 2 = e ^ 2 := by rw [he, sq_abs]
    rw [e2] at k
    have l1 : -(m * e) ≤ s * (β - β₀) := back β hβ
    have B1 : 0 < B := by
      rcases B0.eq_or_lt with z | z
      · rw [← z, zero_mul] at c; exact absurd c (not_le.mpr g0)
      · exact z
    have e1 : 0 < e := by
      rcases e0.eq_or_lt with z | z
      · rw [← z, mul_zero] at c; exact absurd c (not_le.mpr g0)
      · exact z
    have main : 0 < 2 * A₁ * (-(m * e) + g * h + 1 / 2 * (A₁ * h ^ 2 + A₂ * e ^ 2 - 2 * B * (h * e))) := by
      have c1 := mul_lt_mul_of_pos_right (left B1.ne') e1
      have c2 := mul_le_mul_of_nonneg_right conv (sq_nonneg e)
      have c3 := sq_nonneg (A₁ * h - (B * e - g))
      have c4 : 0 ≤ (B * e - g) * g := mul_nonneg (sub_nonneg.mpr c) g0.le
      have id : 2 * A₁ * (-(m * e) + g * h + 1 / 2 * (A₁ * h ^ 2 + A₂ * e ^ 2 - 2 * B * (h * e))) =
          (B * g * e - 2 * A₁ * m * e) + (A₁ * A₂ * e ^ 2 - B ^ 2 * e ^ 2) + (A₁ * h - (B * e - g)) ^ 2 + (B * e - g) * g := by ring
      rw [id]; linarith
    have pos := (mul_pos_iff_of_pos_left (by positivity : (0 : ℝ) < 2 * A₁)).mp main
    linarith

variable {κ κ' : Type*} {flat : κ → Rect} {steep : κ' → Steep}

/-- **No best answer, with the package's numbers**, where the lowest law met is the limit `(h₀, 0)`. `K` is the rectangle left out around it. Its bends show in one of the two ways
of the package that `S` rises from the side where `β = 0` (`way`): the slope up is enough for all of `K`, or `S` is convex over `K`. The rectangles are settled for an `f` above
that limit, and every Weibull is in one of them or in `K`. Then there is no best answer. -/
theorem none_from_the_foot (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (B0 : 0 ≤ B)
    (hu : 0 ≤ u₀) (hu₁ : 0 < u₁) (hv₁ : 0 < v₁) (hW : Worked w p a x b A P u₀ u₁ 0 v₁ A₁ A₂ B) (hin : h₀ ∈ Icc u₀ u₁)
    (way : (∃ s, (h₀ - u₀ ≤ s ∧ u₁ - h₀ ≤ s) ∧ B * s < slopeB (squaresAt w p a x b A P) h₀ 0 + min A₂ 0 / 2 * v₁) ∨
      (0 < A₂ ∧ B ^ 2 ≤ A₁ * A₂ ∧ 0 < slopeB (squaresAt w p a x b A P) h₀ 0 ∧
        ∃ m, (∀ h ∈ Icc u₀ u₁, -(m * |h - h₀|) ≤ slopeH (squaresAt w p a x b A P) h₀ 0 * (h - h₀)) ∧ (B ≠ 0 → 2 * A₂ * m < B * slopeB (squaresAt w p a x b A P) h₀ 0)))
    (hf : squaresAt w p a x b A P h₀ 0 < f)
    (sides : ∀ k, 0 ≤ (flat k).h0 ∧ 0 ≤ (flat k).b0) (sides' : ∀ k, 0 ≤ (steep k).a0 ∧ 0 ≤ (steep k).b0) (settled : ∀ k, Settled w p a x b A P f (flat k))
    (settled' : ∀ k, SteepSettled w p a x b f (steep k))
    (cover : ∀ α β, 0 < α → 0 < β → (height A P α β ∈ Icc u₀ u₁ ∧ β ∈ Icc 0 v₁) ∨ Covered A P flat steep α β) : ¬∃ α β, IsLeast w p a x b α β := by
  obtain ⟨h', hh', low⟩ := isCompact_Icc.exists_isMinOn ⟨h₀, hin⟩
    (((plane_smooth hs hA hP ha).continuous.comp (by fun_prop : Continuous fun h : ℝ => (h, (0 : ℝ)))).continuousOn (s := Icc u₀ u₁))
  have low : ∀ h ∈ Icc u₀ u₁, squaresAt w p a x b A P h' 0 ≤ squaresAt w p a x b A P h 0 := fun h hh => low hh
  refine none_by_cells (N := fun α β => height A P α β ∈ Icc u₀ u₁ ∧ β ∈ Icc 0 v₁) hs hA hP ha
    (sides_are_limits hs hA hP ha (hu.trans hh'.1) le_rfl (Or.inr rfl)) ((low h₀ hin).trans_lt hf) (fun α β hα hβ k => ?_) sides sides' settled settled' cover
  rw [squares_by_height hs hA hP hα hβ]
  have hb := bends_bounded hs hA hP ha hu hu₁ le_rfl hv₁ hW
  rcases way with ⟨s, hs', up⟩ | ⟨p₂, conv, g0, m, back, left⟩
  · exact (low _ k.1).trans_lt (rises_from_the_foot hs hA hP ha B0 hb hin hs' up _ k.1 _ k.2 hβ)
  · rcases foot_by_convexity hs hA hP ha B0 p₂ conv hb hin g0 back left _ k.1 _ k.2 hβ with c | c
    · exact (low _ k.1).trans_lt c
    · exact (low _ hin).trans_lt c

/-- **The same where it is the limit `(0, β₀)`.** -/
theorem none_from_the_side (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (B0 : 0 ≤ B)
    (hv : 0 ≤ v₀) (hu₁ : 0 < u₁) (hv₁ : 0 < v₁) (hW : Worked w p a x b A P 0 u₁ v₀ v₁ A₁ A₂ B) (hin : β₀ ∈ Icc v₀ v₁)
    (way : (∃ s, (β₀ - v₀ ≤ s ∧ v₁ - β₀ ≤ s) ∧ B * s < slopeH (squaresAt w p a x b A P) 0 β₀ + min A₁ 0 / 2 * u₁) ∨
      (0 < A₁ ∧ B ^ 2 ≤ A₁ * A₂ ∧ 0 < slopeH (squaresAt w p a x b A P) 0 β₀ ∧
        ∃ m, (∀ β ∈ Icc v₀ v₁, -(m * |β - β₀|) ≤ slopeB (squaresAt w p a x b A P) 0 β₀ * (β - β₀)) ∧ (B ≠ 0 → 2 * A₁ * m < B * slopeH (squaresAt w p a x b A P) 0 β₀)))
    (hf : squaresAt w p a x b A P 0 β₀ < f)
    (sides : ∀ k, 0 ≤ (flat k).h0 ∧ 0 ≤ (flat k).b0) (sides' : ∀ k, 0 ≤ (steep k).a0 ∧ 0 ≤ (steep k).b0) (settled : ∀ k, Settled w p a x b A P f (flat k))
    (settled' : ∀ k, SteepSettled w p a x b f (steep k))
    (cover : ∀ α β, 0 < α → 0 < β → (height A P α β ∈ Icc 0 u₁ ∧ β ∈ Icc v₀ v₁) ∨ Covered A P flat steep α β) : ¬∃ α β, IsLeast w p a x b α β := by
  obtain ⟨β', hβ', low⟩ := isCompact_Icc.exists_isMinOn ⟨β₀, hin⟩
    (((plane_smooth hs hA hP ha).continuous.comp (by fun_prop : Continuous fun β : ℝ => ((0 : ℝ), β))).continuousOn (s := Icc v₀ v₁))
  have low : ∀ β ∈ Icc v₀ v₁, squaresAt w p a x b A P 0 β' ≤ squaresAt w p a x b A P 0 β := fun β hβ => low hβ
  refine none_by_cells (N := fun α β => height A P α β ∈ Icc 0 u₁ ∧ β ∈ Icc v₀ v₁) hs hA hP ha
    (sides_are_limits hs hA hP ha le_rfl (hv.trans hβ'.1) (Or.inl rfl)) ((low β₀ hin).trans_lt hf) (fun α β hα hβ k => ?_) sides sides' settled settled' cover
  rw [squares_by_height hs hA hP hα hβ]
  have hb := bends_bounded hs hA hP ha le_rfl hu₁ hv hv₁ hW
  have hh := height_pos hA hP hα hβ
  rcases way with ⟨s, hs', up⟩ | ⟨p₁, conv, g0, m, back, left⟩
  · exact (low _ k.2).trans_lt (rises_from_the_side hs hA hP ha B0 hb hin hs' up _ k.2 _ k.1 hh)
  · rcases side_by_convexity hs hA hP ha B0 p₁ conv hb hin g0 back left _ k.2 _ k.1 hh with c | c
    · exact (low _ k.2).trans_lt c
    · exact (low _ hin).trans_lt c

end Surpyval.MeasureWindowNone

#print axioms Surpyval.MeasureWindowNone.rises_from_the_foot
#print axioms Surpyval.MeasureWindowNone.rises_from_the_side
#print axioms Surpyval.MeasureWindowNone.foot_by_convexity
#print axioms Surpyval.MeasureWindowNone.side_by_convexity
#print axioms Surpyval.MeasureWindowNone.none_from_the_foot
#print axioms Surpyval.MeasureWindowNone.none_from_the_side
