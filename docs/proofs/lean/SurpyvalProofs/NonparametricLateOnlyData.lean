import SurpyvalProofs.Windows

/-!
# What the theorem on late entry with one best answer is about

Theorem 26 of `docs/proofs/nonparametric.rst`, to compare with the page. The pieces are `0, …, K - 1` (the page counts from 1). Row `i` has the support from piece `a i` to piece `b i`, was seen through the
window from piece `w i` to the last one, and has the count `n i`. The end `k` is where piece `k` begins.
-/

open Set

namespace Surpyval.NonparametricLateOnly

open NP

variable {ι : Type*} [Fintype ι]

/-- The pieces from `a` to `b`. -/
def run (K a b : ℕ) : Set (Fin K) := {k | a ≤ k ∧ (k : ℕ) ≤ b}

/-- The pieces from `w` on. -/
def after (K w : ℕ) : Set (Fin K) := {k | w ≤ (k : ℕ)}

/-- Rows with late entry, on pieces that some row tells apart. `last` is the page's `a*`: the last piece at which a support starts. -/
structure IsLateRows (K : ℕ) (a b w : ι → ℕ) (n : ι → ℝ) (last : ℕ) : Prop where
  entry : ∀ i, w i ≤ a i
  order : ∀ i, a i ≤ b i
  inside : ∀ i, b i < K
  pos : ∀ i, 0 < n i
  le_last : ∀ i, a i ≤ last
  at_last : ∃ i, a i = last
  /-- no two pieces lie in the same supports and windows -/
  apart : ∀ k l : Fin K, k ≠ l → ∃ i, ¬ ((k ∈ run K (a i) (b i) ↔ l ∈ run K (a i) (b i)) ∧ (k ∈ after K (w i) ↔ l ∈ after K (w i)))

variable {κ : Type*} [Fintype κ]

open Classical in
/-- The slope of the log-likelihood in the mass of the piece `k`: the page's `D_k`. -/
noncomputable def slope (S W : ι → Set κ) (n : ι → ℝ) (p : κ → ℝ) (k : κ) : ℝ :=
  (∑ i, if k ∈ S i then n i / massOf p (S i) else 0) - ∑ i, if k ∈ W i then n i / massOf p (W i) else 0

/-- A best answer with the sum 1. -/
def Best (S W : ι → Set κ) (n : ι → ℝ) (p : κ → ℝ) : Prop := PieceBest S W n p ∧ ∑ k, p k = 1

/-- The arrows between the ends `0, …, last`. `D` are the slopes, by the piece's number. -/
inductive Arrow (K : ℕ) (a b : ι → ℕ) (last : ℕ) (p D : Fin K → ℝ) : ℕ → ℕ → Prop
  /-- (a), both ways, for a row whose support ends before `last` -/
  | row_up (i : ι) (h : b i < last) : Arrow K a b last p D (a i) (b i + 1)
  | row_down (i : ι) (h : b i < last) : Arrow K a b last p D (b i + 1) (a i)
  /-- (b), both ways, over a piece with a slope below 0 -/
  | fall_up (k : Fin K) (h : (k : ℕ) < last) (hD : D k < 0) : Arrow K a b last p D k (k + 1)
  | fall_down (k : Fin K) (h : (k : ℕ) < last) (hD : D k < 0) : Arrow K a b last p D (k + 1) k
  /-- (c), one way, over a piece without mass and with the slope 0 -/
  | level (k : Fin K) (h : (k : ℕ) < last) (hp : p k = 0) (hD : D k = 0) : Arrow K a b last p D k (k + 1)

end Surpyval.NonparametricLateOnly
