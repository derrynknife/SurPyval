import SurpyvalProofs.MeasureWindowBendsFit
import SurpyvalProofs.MeasureWindowRangesChance

/-!
# Units seen through windows: Theorem 36b with the numbers of Theorem 36a

`MeasureWindowBendsFit.lean` bounds the second derivatives of the sum of squares from numbers between which `ρ`, `σ` and the chance of each point lie. Here these are the ones
that the package works out from the sides of the rectangle and the ages alone, by Theorem 36a (`packageKnown`, `packageKnown_holds`). So the numbers `A₁`, `A₂` and `B` of Theorem
36, parts 2 to 4, are worked out with nothing taken as known: `package_bends`, `line_package_bends`. `package_worked` and `line_package_worked` give the theorems of
`MeasureWindowBendsFit.lean` their hypothesis.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureWindowBendsKnown

open MeasureWindowSquares MeasureWindowCorners MeasureWindowCells MeasureWindowEdges MeasureWindowBends MeasureWindowBendsRules MeasureWindowBendsFit MeasureWindowRanges

set_option linter.unusedSectionVars false

section One

variable {A P u₀ u₁ v₀ v₁ u v a x : ℝ} {b : WithTop ℝ}

/-- The number above `ρ` over a side that ends at a shape `v₁` is a number: one of the two that Theorem 36a has is. -/
lemma rhoHigh_finite (hA : 0 ≤ A) (hu : A ≤ u) : rhoHigh A P v₀ (v₁ : ℝ) u v ≠ ⊤ := by
  rw [rhoHigh]
  rcases hA.eq_or_lt with rfl | hA
  · refine ne_top_of_le_ne_top ?_ (min_le_left _ _)
    have e : lineHigh (v / P) v₀ (v₁ : ℝ) = (max ((v / P) ^ v₀) ((v / P) ^ v₁) : ℝ) := rfl
    rw [partsHigh, ite_eq_right (by simp), e]
    exact WithTop.coe_ne_top
  · refine ne_top_of_le_ne_top ?_ (min_le_right _ _)
    have u0 := (hA.trans_le hu).ne'
    obtain ⟨s, e⟩ : ∃ s : ℝ, slopeHigh A P v₀ (v₁ : ℝ) u v = s := by
      rw [slopeHigh, ite_eq_right u0, ite_eq_right hA.ne']
      split_ifs
      · exact ⟨_, rfl⟩
      · exact ⟨_, rfl⟩
    rw [bySlopeHigh_of_coe e]
    exact WithTop.coe_ne_top

/-- **The package's two numbers for `ρ`** (with `v` the age) and for `σ` (with `v` the end) over the side of the shapes from `v₀` to `v₁`: the lesser and the greater of those at
its two ends for a window from the first start to the last age or later (`level`), and else those of Theorem 36a, parts 2 and 3. -/
noncomputable def shareEnds (A P v₀ v₁ : ℝ) (level : Prop) [Decidable level] (u v : ℝ) : ℝ × ℝ :=
  if level then (min (MeasureWindowCorners.rho A P v₀ u v) (MeasureWindowCorners.rho A P v₁ u v), max (MeasureWindowCorners.rho A P v₀ u v) (MeasureWindowCorners.rho A P v₁ u v))
  else (rhoLow A P v₀ (v₁ : ℝ) u v, (rhoHigh A P v₀ (v₁ : ℝ) u v).untopD 0)

open Classical in
/-- **What the package knows of a point over a rectangle**, worked out from its sides and the ages alone (Theorem 36a). -/
noncomputable def packageKnown (A P u₀ u₁ v₀ v₁ a x : ℝ) (b : WithTop ℝ) : Known :=
  let level := a = A ∧ (P : WithTop ℝ) ≤ b
  let ρ := shareEnds A P v₀ v₁ level a x
  let σ := match b with
    | ⊤ => (0, 0)
    | (c : ℝ) => shareEnds A P v₀ v₁ level a c
  ⟨ρ.1, ρ.2, σ.1, σ.2, cellLow A P ⟨u₀, u₁, v₀, v₁⟩ a x b, cellHigh A P ⟨u₀, u₁, v₀, v₁⟩ a x b⟩

lemma shareEnds_hold (hA : 0 ≤ A) (hP : A < P) (hu : A ≤ u) (huv : u < v) (h0 : 0 ≤ v₀) (hv : v₀ ≤ v₁) {level : Prop} [Decidable level]
    (hl : level → u = A ∧ (v ≤ P ∨ P ≤ v)) : 0 ≤ (shareEnds A P v₀ v₁ level u v).1 ∧
      ∀ β ∈ Icc v₀ v₁, 0 < β → MeasureWindowCorners.rho A P β u v ∈ Icc (shareEnds A P v₀ v₁ level u v).1 (shareEnds A P v₀ v₁ level u v).2 := by
  rw [shareEnds]
  split_ifs with c
  · obtain ⟨rfl, k⟩ := hl c
    refine ⟨le_min (rho_nonneg hA hP h0 le_rfl huv) (rho_nonneg hA hP (h0.trans hv) le_rfl huv), fun β hβ _ => ?_⟩
    have b0 := h0.trans hβ.1
    rcases k with k | k
    · exact ⟨(min_le_right _ _).trans (rho_falls hA b0 hβ.2 huv k), (rho_falls hA h0 hβ.1 huv k).trans (le_max_left _ _)⟩
    · exact ⟨(min_le_left _ _).trans (rho_rises hA hP h0 hβ.1 k), (rho_rises hA hP b0 hβ.2 k).trans (le_max_right _ _)⟩
  · refine ⟨rhoLow_nonneg hA hP hu huv h0, fun β hβ b0 => ?_⟩
    obtain ⟨k1, k2⟩ := rho_ranges hA hP hu huv h0 b0 hβ.1 (WithTop.coe_le_coe.mpr hβ.2)
    refine ⟨k1, ?_⟩
    have f := rhoHigh_finite (P := P) (v₀ := v₀) (v₁ := v₁) (v := v) hA hu
    obtain ⟨t, e⟩ := WithTop.ne_top_iff_exists.mp f
    rw [← e] at k2 ⊢
    exact WithTop.coe_le_coe.mp k2

/-- **They are numbers between which `ρ`, `σ` and the chance lie**: what Theorem 36b asks. -/
theorem packageKnown_holds (hA : 0 ≤ A) (hP : A < P) (ha : A ≤ a) (hx : a < x) (hxP : x ≤ P) (hb : (x : WithTop ℝ) < b) (hu : 0 ≤ u₀) (hv : 0 ≤ v₀) (hv' : v₀ ≤ v₁) :
    (packageKnown A P u₀ u₁ v₀ v₁ a x b).Holds A P u₀ u₁ v₀ v₁ a x b := by
  classical
  have ch : ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc v₀ v₁, 0 < h → 0 < β →
      chanceAt A P h β a x b ∈ Icc (cellLow A P ⟨u₀, u₁, v₀, v₁⟩ a x b) (cellHigh A P ⟨u₀, u₁, v₀, v₁⟩ a x b) := fun h hh β hβ h0 b0 =>
    chance_between (R := ⟨u₀, u₁, v₀, v₁⟩) hA hP ha hx hxP hb hu hv h0 b0 ⟨⟨hh.1, WithTop.coe_le_coe.mpr hh.2⟩, hβ.1, WithTop.coe_le_coe.mpr hβ.2⟩
  have r := shareEnds_hold (level := a = A ∧ (P : WithTop ℝ) ≤ b) hA hP ha hx hv hv' fun h => ⟨h.1, Or.inl hxP⟩
  induction b using WithTop.recTopCoe with
  | top => exact ⟨r.1, r.2, le_rfl, fun c hc => absurd hc WithTop.top_ne_coe, ch⟩
  | coe c =>
    have s := shareEnds_hold (level := a = A ∧ (P : WithTop ℝ) ≤ (c : WithTop ℝ)) hA hP ha (hx.trans (WithTop.coe_lt_coe.mp hb)) hv hv' fun h =>
      ⟨h.1, Or.inr (WithTop.coe_le_coe.mp h.2)⟩
    refine ⟨r.1, r.2, s.1, fun c' hc => ?_, ch⟩
    obtain rfl := WithTop.coe_injective hc
    exact s.2

end One

variable {ι : Type*} [Fintype ι] {w p a x : ι → ℝ} {b : ι → WithTop ℝ} {A P u₀ u₁ v₀ v₁ A₁ A₂ B : ℝ}

/-- **Theorems 36a and 36b together**: with `A₁`, `A₂` and `B` worked out from the sides of the rectangle, the ages, the windows and the plotted chances alone, `S_hh ≥ A₁`,
`S_ββ ≥ A₂` and `|S_hβ| ≤ B` over all of the rectangle. Nothing is taken as known. -/
theorem package_worked (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (hx : ∀ i, x i ≤ P) (hu : 0 ≤ u₀) (hv : 0 ≤ v₀) (hv' : v₀ ≤ v₁) (more : ι → Bool)
    {E : ι → Known} (hE : ∀ i, E i = packageKnown A P u₀ u₁ v₀ v₁ (a i) (x i) (b i)) {f : ι → Five}
    (hf : ∀ i, f i = pointBounds A P u₀ u₁ v₀ v₁ (more i) (E i) (a i) (x i) (b i))
    (h1 : (A₁ : EReal) ≤ (Bounds.sumOf w fun i => partHH (E i) (p i) (f i)).lo) (h2 : (A₂ : EReal) ≤ (Bounds.sumOf w fun i => partBB (E i) (p i) (f i)).lo)
    (h3 : ((-B : ℝ) : EReal) ≤ (Bounds.sumOf w fun i => partHB (E i) (p i) (f i)).lo) (h4 : (Bounds.sumOf w fun i => partHB (E i) (p i) (f i)).hi ≤ (B : EReal)) :
    Worked w p a x b A P u₀ u₁ v₀ v₁ A₁ A₂ B := by
  obtain rfl := funext hf
  exact ⟨more, E, fun i => hE i ▸ packageKnown_holds hA hP (ha i) (hs.after i) (hx i) (hs.before i) hu hv hv', h1, h2, h3, h4⟩

/-- The same said of the second derivatives themselves. -/
theorem package_bends (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (hx : ∀ i, x i ≤ P) (hu : 0 ≤ u₀) (hu₁ : 0 < u₁) (hv : 0 ≤ v₀) (hv₁ : 0 < v₁)
    (hv' : v₀ ≤ v₁) (more : ι → Bool) {E : ι → Known} (hE : ∀ i, E i = packageKnown A P u₀ u₁ v₀ v₁ (a i) (x i) (b i)) {f : ι → Five}
    (hf : ∀ i, f i = pointBounds A P u₀ u₁ v₀ v₁ (more i) (E i) (a i) (x i) (b i))
    (h1 : (A₁ : EReal) ≤ (Bounds.sumOf w fun i => partHH (E i) (p i) (f i)).lo) (h2 : (A₂ : EReal) ≤ (Bounds.sumOf w fun i => partBB (E i) (p i) (f i)).lo)
    (h3 : ((-B : ℝ) : EReal) ≤ (Bounds.sumOf w fun i => partHB (E i) (p i) (f i)).lo) (h4 : (Bounds.sumOf w fun i => partHB (E i) (p i) (f i)).hi ≤ (B : EReal)) :
    ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc v₀ v₁, A₁ ≤ bendHH (squaresAt w p a x b A P) h β ∧ A₂ ≤ bendBB (squaresAt w p a x b A P) h β ∧ |bendHB (squaresAt w p a x b A P) h β| ≤ B :=
  bends_bounded hs hA hP ha hu hu₁ hv hv₁ (package_worked hs hA hP ha hx hu hv hv' more hE hf h1 h2 h3 h4)

/-- **With the shape held** at `β`: the number for `S_hh` from the numbers of Theorem 36a. -/
theorem line_package_worked {β m : ℝ} (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (hx : ∀ i, x i ≤ P) (hβ : 0 < β) (hu : 0 ≤ u₀) (more : ι → Bool)
    (h1 : (m : EReal) ≤ (Bounds.sumOf w fun i => partHH (packageKnown A P u₀ u₁ β β (a i) (x i) (b i)) (p i)
      (pointBounds A P u₀ u₁ β β (more i) (packageKnown A P u₀ u₁ β β (a i) (x i) (b i)) (a i) (x i) (b i))).lo) : LineWorked w p a x b A P β u₀ u₁ m :=
  ⟨more, _, fun i => packageKnown_holds hA hP (ha i) (hs.after i) (hx i) (hs.before i) hu hβ.le le_rfl, h1⟩

theorem line_package_bends {β m : ℝ} (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (hx : ∀ i, x i ≤ P) (hβ : 0 < β) (hu : 0 ≤ u₀) (hu₁ : 0 < u₁)
    (more : ι → Bool) (h1 : (m : EReal) ≤ (Bounds.sumOf w fun i => partHH (packageKnown A P u₀ u₁ β β (a i) (x i) (b i)) (p i)
      (pointBounds A P u₀ u₁ β β (more i) (packageKnown A P u₀ u₁ β β (a i) (x i) (b i)) (a i) (x i) (b i))).lo) :
    ∀ h ∈ Icc u₀ u₁, m ≤ bendHH (squaresAt w p a x b A P) h β :=
  line_bends hs hA hP ha hβ hu hu₁ (line_package_worked hs hA hP ha hx hβ hu more h1)

end Surpyval.MeasureWindowBendsKnown

#print axioms Surpyval.MeasureWindowBendsKnown.packageKnown_holds
#print axioms Surpyval.MeasureWindowBendsKnown.package_worked
#print axioms Surpyval.MeasureWindowBendsKnown.package_bends
#print axioms Surpyval.MeasureWindowBendsKnown.line_package_bends
