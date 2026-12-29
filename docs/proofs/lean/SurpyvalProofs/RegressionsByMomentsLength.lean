import SurpyvalProofs.RegressionsByMomentsOneAnswer

/-!
# Lengths in the units of a curvature

For a matrix `A` that is above `0`: Schwarz's inequality for `v ⬝ᵥ A v` with the inverse of `A` for the
slopes, and its other half. They are used for Theorems 2 and 3 of `docs/proofs/regressions_by_moments.rst`.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.RegressionsByMomentsLength

variable {κ : Type*} [Fintype κ]

/-- The square of the length of a step `v` in the units of `A`: the page's `|v|_A ^ 2 = v' A v`. -/
def stepSq (A : Matrix κ κ ℝ) (v : κ → ℝ) : ℝ := v ⬝ᵥ A *ᵥ v

/-- The square of the length of a slope `g`: the page's `g' A⁻¹ g`. -/
noncomputable def slopeSq [DecidableEq κ] (A : Matrix κ κ ℝ) (g : κ → ℝ) : ℝ := g ⬝ᵥ A⁻¹ *ᵥ g

variable {A : Matrix κ κ ℝ}

lemma stepSq_pos (hA : A.PosDef) {v : κ → ℝ} (hv : v ≠ 0) : 0 < stepSq A v := by
  simpa [stepSq] using hA.dotProduct_mulVec_pos hv

lemma stepSq_nonneg (hA : A.PosDef) (v : κ → ℝ) : 0 ≤ stepSq A v := by
  simpa [stepSq] using hA.posSemidef.dotProduct_mulVec_nonneg v

lemma mulVec_inv [DecidableEq κ] (hA : A.PosDef) (g : κ → ℝ) : A *ᵥ (A⁻¹ *ᵥ g) = g := by
  rw [mulVec_mulVec, mul_nonsing_inv _ ((isUnit_iff_isUnit_det A).mp hA.isUnit), one_mulVec]

lemma symm (hA : A.PosDef) (v w : κ → ℝ) : v ⬝ᵥ A *ᵥ w = w ⬝ᵥ A *ᵥ v := by
  have h : Aᵀ = A := (by simpa using hA.isHermitian : A.IsSymm)
  rw [dotProduct_mulVec, ← mulVec_transpose, h, dotProduct_comm]

variable [DecidableEq κ]

/-- The length of a slope is that of the step that has it. -/
lemma slopeSq_eq (hA : A.PosDef) (g : κ → ℝ) : slopeSq A g = stepSq A (A⁻¹ *ᵥ g) := by
  rw [stepSq, mulVec_inv hA, slopeSq, dotProduct_comm]

lemma slopeSq_nonneg (hA : A.PosDef) (g : κ → ℝ) : 0 ≤ slopeSq A g := by
  rw [slopeSq_eq hA]; exact stepSq_nonneg hA _

/-- Schwarz's inequality. -/
lemma sq_le (hA : A.PosDef) (g v : κ → ℝ) : (g ⬝ᵥ v) ^ 2 ≤ slopeSq A g * stepSq A v := by
  set w := A⁻¹ *ᵥ g with hw
  have hg : g ⬝ᵥ v = v ⬝ᵥ A *ᵥ w := by rw [hw, mulVec_inv hA, dotProduct_comm]
  have h : ∀ t : ℝ, 0 ≤ stepSq A w * (t * t) + (2 * (g ⬝ᵥ v)) * t + stepSq A v := by
    intro t
    have h1 := stepSq_nonneg hA (v + t • w)
    have h2 : stepSq A (v + t • w) = stepSq A w * (t * t) + (2 * (g ⬝ᵥ v)) * t + stepSq A v := by
      simp only [stepSq, mulVec_add, mulVec_smul, dotProduct_add, add_dotProduct, dotProduct_smul,
        smul_dotProduct, smul_eq_mul]
      rw [symm hA w v, ← hg]; ring
    rwa [h2] at h1
  have := discrim_le_zero h
  rw [slopeSq_eq hA, ← hw]
  unfold discrim at this
  nlinarith

/-- The other half: a slope that is at most `M` times the length on every step is no longer than `M`. -/
lemma slopeSq_le (hA : A.PosDef) {g : κ → ℝ} {M : ℝ} (hM : 0 ≤ M) (h : ∀ v, (g ⬝ᵥ v) ^ 2 ≤ M * stepSq A v) :
    slopeSq A g ≤ M := by
  have h1 := h (A⁻¹ *ᵥ g)
  rw [← slopeSq_eq hA] at h1
  change slopeSq A g ^ 2 ≤ _ at h1
  rcases (slopeSq_nonneg hA g).eq_or_lt with h0 | h0
  · exact h0 ▸ hM
  · nlinarith

end Surpyval.RegressionsByMomentsLength
