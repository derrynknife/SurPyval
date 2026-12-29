import SurpyvalProofs.MultistateNearFitVerified

/-!
# Causes with a law each, and windows: outside of the box

Of `docs/proofs/multistate.rst`, the step from Theorem 22 to what is proven of a fit: ranges of ratios that cover all of them, from 0 to infinity, and outside of the box one of the
half spaces, each taken in by one more multiplier.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateRatio

open FirstPageLaw FirstPageFamilies MultistateLaws

variable {E : Type*} [AddCommGroup E] [Module ℝ E] {K : Type*} [Fintype K] [DecidableEq K] {m : ℕ}

/-- A range of ratios `b j / b k`, of which an upper end can be infinite, and the bounds chosen for it. -/
structure RatioRange (K : Type*) (m : ℕ) where
  ρ₀ : K → K → ℝ
  ρ₁ : K → K → EReal
  P : Fin m → K → Pick

/-- The parameters in the range. -/
def RatioRange.In (x : RatioRange K m) (D : Setting E K m) : Set E :=
  {θ | θ ∈ D.Slopes ∧ ∀ k j, j ≠ k → x.ρ₀ k j ≤ D.b j θ / D.b k θ ∧ ((D.b j θ / D.b k θ : ℝ) : EReal) ≤ x.ρ₁ k j}

/-- The bounds can be used: that from the end of a window only where the largest ratio is finite. -/
def RatioRange.Ok (x : RatioRange K m) (D : Setting E K m) : Prop :=
  PicksOk D x.P ∧ ∀ i l r k, (D.rows i).seen = .within l r k → ∀ j, x.ρ₁ k j = ⊤ → ∀ y₂, x.P i j ≠ .high y₂

/-- The page's `U` over the range. -/
noncomputable def RatioRange.U (x : RatioRange K m) (D : Setting E K m) : E → ℝ := upper D x.ρ₀ (fun k j => (x.ρ₁ k j).toReal) x.P

/-- Theorem 22 over a range that can go up to infinity. -/
lemma range_above_top (D : Setting E K m) (hD : D.Legal) {x : RatioRange K m} (hx : x.Ok D) {θ : E} (hθ : θ ∈ x.In D) : D.ell θ ≤ x.U D θ := by
  classical
  -- in the place of infinity, the ratio itself: it is not read
  set ρ : K → K → ℝ := fun k j => if x.ρ₁ k j = ⊤ then D.b j θ / D.b k θ else (x.ρ₁ k j).toReal
  have h1 : θ ∈ Range D x.ρ₀ ρ := ⟨hθ.1, fun k j hj => ⟨(hθ.2 k j hj).1, by
    have h2 := (hθ.2 k j hj).2
    simp only [ρ]
    split_ifs with h
    · exact le_rfl
    · have hb : x.ρ₁ k j ≠ ⊥ := fun h' => by rw [h'] at h2; exact absurd h2 (not_le.mpr (EReal.bot_lt_coe _))
      exact EReal.coe_le_coe_iff.mp (by rwa [EReal.coe_toReal h hb])⟩⟩
  refine (ratio_range_above D hD hx.1 h1).trans (le_of_eq ?_)
  unfold RatioRange.U upper
  refine Finset.sum_congr rfl fun i _ => ?_
  congr 1
  cases e : (D.rows i).seen with
  | within l r k =>
    simp only
    congr 2
    funext z
    congr 1
    refine Finset.prod_congr rfl fun j _ => ?_
    have hno := hx.2 i l r k e j
    cases hp : x.P i j with
    | low y₁ => rfl
    | one => rfl
    | high y₂ =>
      have : x.ρ₁ k j ≠ ⊤ := fun h => hno h y₂ hp
      simp only [Pick.place, Pick.rate, ρ, this, ite_false]
  | _ => rfl

/-- What the multipliers add: `ν` for the lower and `ν'` for the upper end of each ratio, and `μ` for a wall `w`. -/
noncomputable def RatioRange.more (x : RatioRange K m) (D : Setting E K m) (ν ν' : K → K → ℝ) (μ : ℝ) (w : E →ᵃ[ℝ] ℝ) (θ : E) : ℝ :=
  (∑ k, ∑ j, (ν k j * (D.b j θ - x.ρ₀ k j * D.b k θ) + ν' k j * ((x.ρ₁ k j).toReal * D.b k θ - D.b j θ))) + μ * w θ

/-- Multipliers that are not below 0, and 0 for an end at infinity and for a cause beside itself. -/
structure Multipliers (x : RatioRange K m) (ν ν' : K → K → ℝ) (μ : ℝ) : Prop where
  low : ∀ k j, 0 ≤ ν k j
  high : ∀ k j, 0 ≤ ν' k j
  wall : 0 ≤ μ
  self : ∀ k, ν k k = 0 ∧ ν' k k = 0
  top : ∀ k j, x.ρ₁ k j = ⊤ → ν' k j = 0

/-- With them the bound is still concave, so that planes bound its highest point. -/
theorem outside_concave (D : Setting E K m) (hD : D.Legal) (x : RatioRange K m) (ν ν' : K → K → ℝ) (μ : ℝ) (w : E →ᵃ[ℝ] ℝ) :
    ConcaveOn ℝ D.Slopes fun θ => x.U D θ + x.more D ν ν' μ w θ := by
  have line : ∀ f : E →ᵃ[ℝ] ℝ, ConcaveOn ℝ D.Slopes fun θ => f θ := fun f =>
    ((concaveOn_id convex_univ).comp_affineMap f).subset (subset_univ _) (slopes_convex D)
  have hs := slopes_convex D
  refine (ratio_range_concave D hD _ _ _).add (ConcaveOn.add (sum_concave _ hs fun k _ => sum_concave _ hs fun j _ => ?_) ?_)
  · refine (line (ν k j • (D.b j - x.ρ₀ k j • D.b k) + ν' k j • ((x.ρ₁ k j).toReal • D.b k - D.b j))).congr fun θ _ => ?_
    simp
  · exact (line (μ • w)).congr fun θ _ => by simp

/-- **After Theorem 22 and Theorem 23** of multistate.rst: outside of the box the log-likelihood is below the fit's. The ranges `x` cover all ratios of the slopes, from 0 to infinity. The
box is where no wall `w h` is above 0 (the `2 d` conditions `± u_i ≤ R`). Over each range either `U`, with multipliers for the ends of the range, is below the fit's log-likelihood
wherever the slopes are above 0; or for each wall it is with one more multiplier for the half space beyond the wall,
or nothing of the range is beyond that wall. -/
theorem outside_below (D : Setting E K m) (hD : D.Legal) {ι H : Type*} {x : ι → RatioRange K m} (hx : ∀ i, (x i).Ok D) (hcover : D.Slopes ⊆ ⋃ i, (x i).In D)
    {w : H → E →ᵃ[ℝ] ℝ} {θ₀ : E}
    (hbound : ∀ i, (∃ ν ν', Multipliers (x i) ν ν' 0 ∧ ∀ θ ∈ D.Slopes, (x i).U D θ + (x i).more D ν ν' 0 0 θ < D.ell θ₀) ∨
      ∀ h, (∀ θ ∈ (x i).In D, w h θ ≤ 0) ∨ ∃ ν ν' μ, Multipliers (x i) ν ν' μ ∧ ∀ θ ∈ D.Slopes, (x i).U D θ + (x i).more D ν ν' μ (w h) θ < D.ell θ₀) :
    ∀ θ ∈ D.Slopes, θ ∉ {θ | ∀ h, w h θ ≤ 0} → D.ell θ < D.ell θ₀ := by
  intro θ hθ hout
  obtain ⟨h, hh⟩ : ∃ h, 0 < w h θ := by simpa using hout
  obtain ⟨i, hi⟩ := mem_iUnion.mp (hcover hθ)
  have habove := range_above_top D hD (hx i) hi
  -- in the range, and beyond the wall, nothing is taken away
  have key : ∀ {ν ν' μ} {f : E →ᵃ[ℝ] ℝ}, Multipliers (x i) ν ν' μ → 0 ≤ f θ → 0 ≤ (x i).more D ν ν' μ f θ := fun {ν ν' μ f} hm hf => by
    refine add_nonneg (Finset.sum_nonneg fun k _ => Finset.sum_nonneg fun j _ => ?_) (mul_nonneg hm.wall hf)
    by_cases hj : j = k
    · subst hj; rw [(hm.self j).1, (hm.self j).2]; simp
    obtain ⟨g0, g1⟩ := hi.2 k j hj
    have hk := hθ k
    refine add_nonneg (mul_nonneg (hm.low k j) (sub_nonneg.mpr ((le_div_iff₀ hk).mp g0))) ?_
    by_cases ht : (x i).ρ₁ k j = ⊤
    · rw [hm.top k j ht, zero_mul]
    · have hb : (x i).ρ₁ k j ≠ ⊥ := fun h' => by rw [h'] at g1; exact absurd g1 (not_le.mpr (EReal.bot_lt_coe _))
      rw [← EReal.coe_toReal ht hb] at g1
      exact mul_nonneg (hm.high k j) (sub_nonneg.mpr ((div_le_iff₀ hk).mp (EReal.coe_le_coe_iff.mp g1)))
  rcases hbound i with ⟨ν, ν', hm, hlt⟩ | hw
  · linarith [hlt θ hθ, key (f := 0) hm (by simp)]
  · rcases hw h with hno | ⟨ν, ν', μ, hm, hlt⟩
    · exact absurd hh (not_lt.mpr (hno θ hi))
    linarith [hlt θ hθ, key hm hh.le]

/-- **What is proven of a fit**, from the ranges and the walls: the box `{θ | ∀ h, w h θ ≤ 0}` is closed and bounded, with every slope above 0, and the fit is in it. With the bounds of
`outside_below`, and `ℓ` in the box above the fit by `δ` at most, there is a best answer, and it is in the box; and no parameters are above the fit by more than `δ`. -/
theorem fit_verified [TopologicalSpace E] (D : Setting E K m) (hD : D.Legal) (ha : ∀ i k, Continuous (D.a i k)) (hb : ∀ k, Continuous (D.b k)) {ι H : Type*}
    {x : ι → RatioRange K m} (hx : ∀ i, (x i).Ok D) (hcover : D.Slopes ⊆ ⋃ i, (x i).In D) {w : H → E →ᵃ[ℝ] ℝ} (hQ : {θ | ∀ h, w h θ ≤ 0} ⊆ D.Slopes)
    (hK : IsCompact {θ | ∀ h, w h θ ≤ 0}) {θ₀ : E} (h₀ : ∀ h, w h θ₀ ≤ 0)
    (hbound : ∀ i, (∃ ν ν', Multipliers (x i) ν ν' 0 ∧ ∀ θ ∈ D.Slopes, (x i).U D θ + (x i).more D ν ν' 0 0 θ < D.ell θ₀) ∨
      ∀ h, (∀ θ ∈ (x i).In D, w h θ ≤ 0) ∨ ∃ ν ν' μ, Multipliers (x i) ν ν' μ ∧ ∀ θ ∈ D.Slopes, (x i).U D θ + (x i).more D ν ν' μ (w h) θ < D.ell θ₀)
    {δ : ℝ} (hin : ∀ θ, (∀ h, w h θ ≤ 0) → D.ell θ ≤ D.ell θ₀ + δ) :
    (∃ θ, (∀ h, w h θ ≤ 0) ∧ Highest D.ell D.Slopes θ) ∧ ∀ θ ∈ D.Slopes, D.ell θ ≤ D.ell θ₀ + δ :=
  near_fit_verified D hD ha hb hQ hK h₀ (outside_below D hD hx hcover hbound) hin

end Surpyval.MultistateRatio

#print axioms Surpyval.MultistateRatio.outside_concave
#print axioms Surpyval.MultistateRatio.outside_below
#print axioms Surpyval.MultistateRatio.fit_verified
