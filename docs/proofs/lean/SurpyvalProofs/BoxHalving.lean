import Mathlib

/-!
# Boxes that are halved until each is done

The computer proofs of the package cover a rectangle by boxes: a box is done if a ceiling over it is at most the level, and if not it is halved across one side. `Halved P` says that this
ended, with `P` the check that was made of a box; `Halved.somewhere` that every point of the rectangle is then in some box that was checked.
-/

namespace Surpyval.BoxHalving

/-- The box with the middle `(a0, s0)` and the half sides `α` and `τ` is done: it passes the check `P`, or it is halved, across one side or the other, and both halves, or boxes a
little larger, are done. -/
inductive Halved (P : ℝ → ℝ → ℝ → ℝ → Prop) : ℝ → ℝ → ℝ → ℝ → Prop
  | whole (a0 s0 α τ : ℝ) (h : P a0 s0 α τ) : Halved P a0 s0 α τ
  | first (a0 s0 α τ α' : ℝ) (hα : α / 2 ≤ α') (h1 : Halved P (a0 - α / 2) s0 α' τ) (h2 : Halved P (a0 + α / 2) s0 α' τ) : Halved P a0 s0 α τ
  | second (a0 s0 α τ τ' : ℝ) (hτ : τ / 2 ≤ τ') (h1 : Halved P a0 (s0 - τ / 2) α τ') (h2 : Halved P a0 (s0 + τ / 2) α τ') : Halved P a0 s0 α τ

/-- Every point of a box that is done lies in a box that passed the check. -/
theorem Halved.somewhere {P : ℝ → ℝ → ℝ → ℝ → Prop} {a0 s0 α τ : ℝ} (h : Halved P a0 s0 α τ) {a s : ℝ} (ha : |a - a0| ≤ α) (hs : |s - s0| ≤ τ) :
    ∃ a1 s1 α1 τ1, P a1 s1 α1 τ1 ∧ |a - a1| ≤ α1 ∧ |s - s1| ≤ τ1 := by
  induction h with
  | whole a0 s0 α τ h => exact ⟨a0, s0, α, τ, h, ha, hs⟩
  | first a0 s0 α τ α' hα _ _ i1 i2 =>
    rw [abs_le] at ha
    rcases le_total a a0 with h | h
    · exact i1 (abs_le.2 ⟨by linarith, by linarith⟩) hs
    · exact i2 (abs_le.2 ⟨by linarith, by linarith⟩) hs
  | second a0 s0 α τ τ' hτ _ _ i1 i2 =>
    rw [abs_le] at hs
    rcases le_total s s0 with h | h
    · exact i1 ha (abs_le.2 ⟨by linarith, by linarith⟩)
    · exact i2 ha (abs_le.2 ⟨by linarith, by linarith⟩)

end Surpyval.BoxHalving

#print axioms Surpyval.BoxHalving.Halved.somewhere
