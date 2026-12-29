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

/-! ## Boxes of any number of sides -/

section Many

variable {q : ℕ}

/-- `d` lies in the box with the middle `m` and the half sides `ρ`. -/
def InBox (m ρ d : Fin q → ℝ) : Prop := ∀ a, |d a - m a| ≤ ρ a

/-- A box is done: it passes the check `P`, or it is cut into finitely many boxes that cover it, each of them done. -/
inductive Cut (P : (Fin q → ℝ) → (Fin q → ℝ) → Prop) : (Fin q → ℝ) → (Fin q → ℝ) → Prop
  | whole (m ρ : Fin q → ℝ) (h : P m ρ) : Cut P m ρ
  | parts (m ρ : Fin q → ℝ) (N : ℕ) (m' ρ' : Fin N → Fin q → ℝ) (hc : ∀ d, InBox m ρ d → ∃ k, InBox (m' k) (ρ' k) d) (h : ∀ k, Cut P (m' k) (ρ' k)) : Cut P m ρ

/-- Every point of a box that is done lies in a box that passed the check. -/
theorem Cut.somewhere {P : (Fin q → ℝ) → (Fin q → ℝ) → Prop} {m ρ : Fin q → ℝ} (h : Cut P m ρ) {d : Fin q → ℝ} (hd : InBox m ρ d) : ∃ m' ρ', P m' ρ' ∧ InBox m' ρ' d := by
  induction h with
  | whole m ρ h => exact ⟨m, ρ, h, hd⟩
  | parts m ρ N m' ρ' hc _ ih =>
    obtain ⟨k, hk⟩ := hc d hd
    exact ih k hk

/-- The cut of the code covers the box: across the side `i`, into `N` equal parts (each at least so wide). -/
theorem cut_covers {m ρ : Fin q → ℝ} (i : Fin q) {N : ℕ} (hN : 0 < N) {w : ℝ} (hw : ρ i / N ≤ w) {d : Fin q → ℝ} (hd : InBox m ρ d) :
    ∃ k : Fin N, InBox (Function.update m i (m i + ρ i * ((2 * (k : ℕ) + 1) / N - 1))) (Function.update ρ i w) d := by
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have h0 := abs_le.1 (hd i)
  have hρ : 0 ≤ ρ i := (abs_nonneg _).trans (hd i)
  -- which part
  have key : ∃ k : Fin N, |d i - (m i + ρ i * ((2 * (k : ℕ) + 1) / N - 1))| ≤ ρ i / N := by
    rcases hρ.eq_or_lt with h | h
    · refine ⟨⟨0, hN⟩, ?_⟩
      have : d i - m i = 0 := by have := h0.1; have := h0.2; linarith
      rw [← h, zero_mul, add_zero, this]; simp
    · set u := (d i - m i + ρ i) / (2 * ρ i) * N with hu
      have hu0 : 0 ≤ u := mul_nonneg (div_nonneg (by linarith [h0.1]) (by linarith)) hN'.le
      have huN : u ≤ N := by
        have : (d i - m i + ρ i) / (2 * ρ i) ≤ 1 := by rw [div_le_one (by linarith)]; linarith [h0.2]
        nlinarith
      have hdu : d i - m i = ρ i * (2 * u / N - 1) := by rw [hu]; field_simp; ring
      have close : ∀ k : ℕ, (k : ℝ) ≤ u → u ≤ k + 1 → |d i - (m i + ρ i * ((2 * (k : ℝ) + 1) / N - 1))| ≤ ρ i / N := fun k h1 h2 => by
        have e : d i - (m i + ρ i * ((2 * (k : ℝ) + 1) / N - 1)) = ρ i / N * (2 * (u - k) - 1) := by
          have : d i = m i + ρ i * (2 * u / N - 1) := by linarith
          rw [this]; ring
        rw [e, abs_mul, abs_of_nonneg (div_nonneg hρ hN'.le)]
        exact mul_le_of_le_one_right (div_nonneg hρ hN'.le) (abs_le.2 ⟨by linarith, by linarith⟩)
      rcases huN.lt_or_eq with h1 | h1
      · refine ⟨⟨⌊u⌋₊, (Nat.floor_lt hu0).2 h1⟩, close _ (Nat.floor_le hu0) (Nat.lt_floor_add_one u).le⟩
      · refine ⟨⟨N - 1, Nat.sub_lt hN one_pos⟩, ?_⟩
        have e : ((N - 1 : ℕ) : ℝ) = N - 1 := by rw [Nat.cast_sub hN, Nat.cast_one]
        exact close (N - 1) (by rw [e]; linarith) (by rw [e]; linarith)
  obtain ⟨k, hk⟩ := key
  refine ⟨k, fun a => ?_⟩
  by_cases ha : a = i
  · subst ha; rw [Function.update_self, Function.update_self]; exact hk.trans hw
  · rw [Function.update_of_ne ha, Function.update_of_ne ha]; exact hd a

end Many

end Surpyval.BoxHalving

#print axioms Surpyval.BoxHalving.Halved.somewhere
#print axioms Surpyval.BoxHalving.Cut.somewhere
#print axioms Surpyval.BoxHalving.cut_covers
