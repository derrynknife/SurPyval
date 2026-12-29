import SurpyvalProofs.Windows

/-!
# What the theorems on boxes are about

"A ceiling for a few windows" in `docs/proofs/nonparametric.rst`, Theorems 29 to 31, to compare with the page. Masses `p` on finitely many pieces `κ` have the sum 1. The windows that are not all the pieces
are `V j`, and a row `i` was seen through the window `w i`: `some j`, or `none` for all the pieces. Its support is `S i` and its count `n i`.
-/

open Set

namespace Surpyval.NonparametricBoxes

open NP

variable {ι κ J : Type*} [Fintype ι] [Fintype κ] [Fintype J]

/-- The window of a row. -/
def windowOf (V : J → Set κ) (w : ι → Option J) (i : ι) : Set κ := (w i).elim univ V

/-- Masses with the sum 1. -/
structure IsMass (p : κ → ℝ) : Prop where
  nonneg : ∀ k, 0 ≤ p k
  one : ∑ k, p k = 1

/-- The rows and windows of the page: a support lies in its window, and each row has a count above 0. -/
structure IsRows (S : ι → Set κ) (V : J → Set κ) (w : ι → Option J) (n : ι → ℝ) : Prop where
  sub : ∀ i, S i ⊆ windowOf V w i
  pos : ∀ i, 0 < n i

/-- The masses under which every row can have been seen: those with a log-likelihood above `-∞`. -/
def Possible (S : ι → Set κ) (p : κ → ℝ) : Prop := ∀ i, 0 < massOf p (S i)

/-- The log-likelihood, where it is not `-∞`. -/
noncomputable def logLik (S : ι → Set κ) (V : J → Set κ) (w : ι → Option J) (n : ι → ℝ) (p : κ → ℝ) : ℝ :=
  ∑ i, n i * (Real.log (massOf p (S i)) - Real.log (massOf p (windowOf V w i)))

open Classical in
/-- The page's `N_j`: the count of the rows with the window `V j`. -/
noncomputable def countOf (w : ι → Option J) (n : ι → ℝ) (j : J) : ℝ := ∑ i, if w i = some j then n i else 0

/-- The box with the ends `l` and `u`: the masses with `l j ≤ p (V j) ≤ u j` for each window. -/
def InBox (V : J → Set κ) (l u : J → ℝ) (p : κ → ℝ) : Prop := ∀ j, l j ≤ massOf p (V j) ∧ massOf p (V j) ≤ u j

open Classical in
/-- `B` is a number that the rows of `R`, all of the window `V j`, never add more than. -/
def Tops (S : ι → Set κ) (V : J → Set κ) (n : ι → ℝ) (R : Finset ι) (j : J) (B : ℝ) : Prop :=
  ∀ p, IsMass p → Possible S p → ∑ i ∈ R, n i * (Real.log (massOf p (S i)) - Real.log (massOf p (V j))) ≤ B

open Classical in
/-- All rows of the window `V j`. -/
noncomputable def rowsOf (w : ι → Option J) (j : J) : Finset ι := Finset.univ.filter fun i => w i = some j

/-- The slope of the chord of `-log` from `l` to `u`: the page's `b_j`. -/
noncomputable def chordSlope (l u : ℝ) : ℝ := (Real.log l - Real.log u) / (u - l)

/-- Its height at 0: the page's `a_j`. -/
noncomputable def chordStart (l u : ℝ) : ℝ := -Real.log l - chordSlope l u * l

open Classical in
/-- The slope of the log-likelihood in the mass of a piece: the page's `D_k`. -/
noncomputable def slope (S : ι → Set κ) (V : J → Set κ) (w : ι → Option J) (n : ι → ℝ) (p : κ → ℝ) (k : κ) : ℝ :=
  (∑ i, if k ∈ S i then n i / massOf p (S i) else 0) - ∑ i, if k ∈ windowOf V w i then n i / massOf p (windowOf V w i) else 0

end Surpyval.NonparametricBoxes
