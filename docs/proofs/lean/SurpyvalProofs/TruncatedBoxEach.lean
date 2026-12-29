import SurpyvalProofs.TruncatedBox

/-!
# The ceiling of a box, with the range of `X` at each member by itself

For **Theorem 12** of `docs/proofs/truncated.rst`, (1) with (2) as the page and SurPyval have it: `X` differs by at most `K` between two ages of the window, at each member of the box by itself. Over the step it may move by more. `rest_apart`: what Taylor's
theorem leaves differs by no more than `K` either. `apart_by_slope`: `K` can be the length of the window times the highest slope of `X` in the age.
-/

open Real Set MeasureTheory

namespace Surpyval.TruncatedBoxEach

open TruncatedBox

/-- `ψ s` along the step, with its first and second derivative. -/
structure Step (ψ ψ₁ ψ₂ : ℝ → ℝ → ℝ) (F : Set ℝ) : Prop where
  one : ∀ y ∈ F, ∀ s ∈ Icc (0 : ℝ) 1, HasDerivAt (fun s => ψ s y) (ψ₁ s y) s
  two : ∀ y ∈ F, ∀ s ∈ Icc (0 : ℝ) 1, HasDerivAt (fun s => ψ₁ s y) (ψ₂ s y) s

variable {ψ ψ₁ ψ₂ : ℝ → ℝ → ℝ} {E F : Set ℝ} {K α β : ℝ}

/-- What is left at `y` less what is left at `y'`. -/
theorem rest_apart (h : Step ψ ψ₁ ψ₂ F) (hK : ∀ s ∈ Icc (0 : ℝ) 1, ∀ y ∈ F, ∀ y' ∈ F, ψ₂ s y - ψ₂ s y' ≤ K) {y y' : ℝ} (hy : y ∈ F) (hy' : y' ∈ F) :
    2 * (ψ 1 y - ψ 0 y - ψ₁ 0 y) - 2 * (ψ 1 y' - ψ 0 y' - ψ₁ 0 y') ≤ K := by
  have := rest_above (g := fun s => ψ s y' - ψ s y) (g' := fun s => ψ₁ s y' - ψ₁ s y) (g'' := fun s => ψ₂ s y' - ψ₂ s y) (k := -K) (fun s hs => (h.one y' hy' s hs).fun_sub (h.one y hy s hs)) (fun s hs => (h.two y' hy' s hs).fun_sub (h.two y hy s hs))
    fun s hs => by linarith [hK s hs y hy y' hy']
  linarith

/-- So it lies in a range of the length `K`. -/
lemma rest_range (h : Step ψ ψ₁ ψ₂ F) (hK : ∀ s ∈ Icc (0 : ℝ) 1, ∀ y ∈ F, ∀ y' ∈ F, ψ₂ s y - ψ₂ s y' ≤ K) (hF : F.Nonempty) : ∃ lo, ∀ y ∈ F, 2 * (ψ 1 y - ψ 0 y - ψ₁ 0 y) ∈ Icc lo (lo + K) := by
  obtain ⟨z, hz⟩ := hF
  set R : ℝ → ℝ := fun y => 2 * (ψ 1 y - ψ 0 y - ψ₁ 0 y) with hR
  have b : BddBelow (R '' F) := ⟨R z - K, by rintro _ ⟨y, hy, rfl⟩; have := rest_apart h hK hz hy; simp only [hR]; linarith⟩
  refine ⟨sInf (R '' F), fun y hy => ⟨csInf_le b ⟨y, hy, rfl⟩, ?_⟩⟩
  have : R y - K ≤ sInf (R '' F) := le_csInf ⟨_, z, hz, rfl⟩ (by rintro _ ⟨y', hy', rfl⟩; have := rest_apart h hK hy hy'; simp only [hR]; linarith)
  change R y ≤ _; linarith

/-- **(1) with (2), a range.** -/
theorem box_range_each (mψ : Measurable (ψ 0)) (mf : Measurable (ψ₁ 0)) (h : Step ψ ψ₁ ψ₂ F) (hE : Good E (ψ 0) (ψ 1) (ψ₁ 0)) (hF : Good F (ψ 0) (ψ 1) (ψ₁ 0)) (hEF : E ⊆ F) (hne : F.Nonempty)
    (hK : ∀ s ∈ Icc (0 : ℝ) 1, ∀ y ∈ F, ∀ y' ∈ F, ψ₂ s y - ψ₂ s y' ≤ K) (hb : ∀ y ∈ E, ψ₁ 0 y ∈ Icc α β) :
    rowRange E F (ψ 1) ≤ rowRange E F (ψ 0) + slopeRange E F (ψ 0) (ψ₁ 0) + (K + (β - α) ^ 2 / 4) / 2 := by
  obtain ⟨lo, hlo⟩ := rest_range h hK hne
  have := box_range mψ mf hE hF hEF hlo hb
  rwa [add_sub_cancel_left] at this

/-- **(1) with (2), an exact failure.** -/
theorem box_known_each (mψ : Measurable (ψ 0)) (mf : Measurable (ψ₁ 0)) (h : Step ψ ψ₁ ψ₂ F) (hF : Good F (ψ 0) (ψ 1) (ψ₁ 0)) {y : ℝ} (hy : y ∈ F) (hK : ∀ s ∈ Icc (0 : ℝ) 1, ∀ y ∈ F, ∀ y' ∈ F, ψ₂ s y - ψ₂ s y' ≤ K) :
    rowKnown y F (ψ 1) ≤ rowKnown y F (ψ 0) + slopeKnown y F (ψ 0) (ψ₁ 0) + K / 2 := by
  obtain ⟨lo, hlo⟩ := rest_range h hK ⟨y, hy⟩
  have := box_known mψ mf hF hy hlo
  rwa [add_sub_cancel_left] at this

/-- **`X` between two ages of a stretch** differs by at most its length times the highest slope. -/
theorem apart_by_slope {X X' : ℝ → ℝ} {l r M : ℝ} (hM : 0 ≤ M) (hd : ∀ y ∈ Ioo l r, HasDerivAt X (X' y) y) (hb : ∀ y ∈ Ioo l r, |X' y| ≤ M) {y y' : ℝ} (hy : y ∈ Ioo l r) (hy' : y' ∈ Ioo l r) : X y - X y' ≤ (r - l) * M := by
  have := (convex_Ioo l r).norm_image_sub_le_of_norm_hasDerivWithin_le (fun y hy => (hd y hy).hasDerivWithinAt) (fun y hy => hb y hy) hy' hy
  rw [Real.norm_eq_abs, Real.norm_eq_abs] at this
  have d : |y - y'| ≤ r - l := abs_le.mpr ⟨by linarith [hy.1, hy'.2], by linarith [hy.2, hy'.1]⟩
  nlinarith [le_abs_self (X y - X y'), mul_le_mul_of_nonneg_left d hM]

end Surpyval.TruncatedBoxEach

#print axioms Surpyval.TruncatedBoxEach.rest_apart
#print axioms Surpyval.TruncatedBoxEach.box_range_each
#print axioms Surpyval.TruncatedBoxEach.box_known_each
#print axioms Surpyval.TruncatedBoxEach.apart_by_slope
